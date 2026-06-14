import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_groupnorm_min_clamp_dropout_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fminf, fmaxf

// Kernel for fused GroupNorm, Min, Clamp, and Dropout
// This kernel assumes NCDHW format for input and output tensors.
__global__ void conv3d_groupnorm_min_clamp_dropout_kernel(
    const float* input, float* output,
    float* norm_mean, float* norm_var,
    float min_value, float max_value, float dropout_p,
    int N, int C, int D, int H, int W, int G) {

    // Each thread processes one group per batch item.
    int total_groups_per_batch = C / G;
    int total_elements_per_batch = D * H * W;
    int total_elements_per_group = total_elements_per_batch / total_groups_per_batch;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_group_elements = N * total_groups_per_batch;

    if (idx < total_group_elements) {
        int n = idx / total_groups_per_batch;
        int g_idx = idx % total_groups_per_batch;

        // Calculate start channel for this group
        int c_start = g_idx * G;
        int c_end = c_start + G;

        // Shared memory for reduction (mean and variance)
        extern __shared__ float s_data[];
        float* s_mean = s_data;
        float* s_var = s_data + blockDim.x;

        float thread_sum = 0.0f;
        float thread_sum_sq = 0.0f;
        int total_elements_in_group = 0;

        // Loop through channels in this group
        for (int c = c_start; c < c_end; ++c) {
            int input_offset = n * C * D * H * W + c * D * H * W;
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        float val = input[input_offset + d * H * W + h * W + w];
                        thread_sum += val;
                        thread_sum_sq += val * val;
                        total_elements_in_group++;
                    }
                }
            }
        }

        s_mean[threadIdx.x] = thread_sum;
        s_var[threadIdx.x] = thread_sum_sq;
        __syncthreads();

        // Perform parallel reduction using shared memory
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_mean[threadIdx.x] += s_mean[threadIdx.x + s];
                s_var[threadIdx.x] += s_var[threadIdx.x + s];
            }
            __syncthreads();
        }

        float mean_val = s_mean[0] / total_elements_in_group;
        float var_val = s_var[0] / total_elements_in_group - mean_val * mean_val;

        // Store computed mean and variance for this group
        if (threadIdx.x == 0) {
            norm_mean[n * total_groups_per_batch + g_idx] = mean_val;
            norm_var[n * total_groups_per_batch + g_idx] = var_val;
        }
        __syncthreads();

        // Apply inverse sqrt variance and subtract mean for normalization
        float inv_std = rsqrtf(var_val + 1e-5f); // Adding small epsilon for numerical stability

        // Loop through channels in this group again for final operations
        for (int c = c_start; c < c_end; ++c) {
            int input_offset = n * C * D * H * W + c * D * H * W;
            int output_offset = n * C * D * H * W + c * D * H * W;
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        float val = input[input_offset + d * H * W + h * W + w];
                        val = (val - mean_val) * inv_std;

                        // Apply min and clamp
                        val = fminf(val, min_value);
                        val = fmaxf(val, min_value);
                        val = fminf(val, max_value);

                        // Apply dropout
                        if (dropout_p > 0.0f && rand() / (float)RAND_MAX < dropout_p) {
                            val = 0.0f;
                        }

                        output[output_offset + d * H * W + h * W + w] = val;
                    }
                }
            }
        }
    }
}

torch::Tensor conv3d_groupnorm_min_clamp_dropout_hip(
    torch::Tensor input,
    torch::Tensor conv_weight,
    torch::Tensor conv_bias,
    float min_value,
    float max_value,
    float dropout_p,
    int groups) {

    // Ensure input is on CUDA device
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32.");

    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Perform convolution operation
    auto conv_output = F::conv3d(input, conv_weight, conv_bias);

    // Get convolution output dimensions
    int conv_C = conv_output.size(1);
    int conv_D = conv_output.size(2);
    int conv_H = conv_output.size(3);
    int conv_W = conv_output.size(4);

    // Allocate output tensor
    auto output = torch::empty_like(conv_output);

    // Allocate temporary tensors for mean and variance (used for GroupNorm)
    auto norm_mean = torch::empty({N, conv_C / groups}, input.options());
    auto norm_var = torch::empty({N, conv_C / groups}, input.options());

    // Calculate kernel launch parameters
    int total_groups_per_batch = conv_C / groups;
    int total_group_elements = N * total_groups_per_batch;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_group_elements + block_size - 1) / block_size;

    // Launch the fused kernel
    hipLaunchKernelGGL(conv3d_groupnorm_min_clamp_dropout_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       2 * block_size * sizeof(float), // Dynamic shared memory for mean and var
                       0, // Stream 0 (default stream)
                       conv_output.data_ptr<float>(),
                       output.data_ptr<float>(),
                       norm_mean.data_ptr<float>(),
                       norm_var.data_ptr<float>(),
                       min_value,
                       max_value,
                       dropout_p,
                       N, conv_C, conv_D, conv_H, conv_W, groups);

    return output;
}
"""

conv3d_groupnorm_min_clamp_dropout = load_inline(
    name="conv3d_groupnorm_min_clamp_dropout",
    cpp_sources=conv3d_groupnorm_min_clamp_dropout_cpp_source,
    functions=["conv3d_groupnorm_min_clamp_dropout_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        self.min_value = min_value
        self.max_value = max_value
        self.dropout_p = dropout_p
        self.groups = groups
        self.conv3d_groupnorm_min_clamp_dropout = conv3d_groupnorm_min_clamp_dropout

    def forward(self, x):
        # Ensure input is on CUDA device
        if not x.is_cuda:
            x = x.cuda()

        # Call the fused HIP kernel
        return self.conv3d_groupnorm_min_clamp_dropout.conv3d_groupnorm_min_clamp_dropout_hip(
            x,
            self.conv.weight,
            self.conv.bias,
            self.min_value,
            self.max_value,
            self.dropout_p,
            self.groups
        )