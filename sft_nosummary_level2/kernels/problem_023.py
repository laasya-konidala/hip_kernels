import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_groupnorm_mean_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

// Fused kernel for GroupNorm and Mean calculation
// This kernel computes the mean and variance for each group and then normalizes
// the input tensor. After normalization, it calculates the mean across the spatial
// dimensions for each batch item.
__global__ void conv3d_groupnorm_mean_kernel(const float* input, float* output,
                                             float* gamma, float* beta,
                                             int N, int C, int D, int H, int W,
                                             int G, int C_per_group) {
    // Each block processes one batch item and one group
    int n_idx = blockIdx.x;
    int g_idx = blockIdx.y;

    if (n_idx < N && g_idx < G) {
        // Calculate the starting channel index for this group
        int start_channel = g_idx * C_per_group;

        // Shared memory for reduction (mean and variance)
        extern __shared__ float s_data[];
        float* s_mean = s_data;
        float* s_var = s_data + blockDim.x;

        float thread_partial_mean = 0.0f;
        float thread_partial_var = 0.0f;
        int total_elements_in_group = N * D * H * W * C_per_group;

        // Each thread processes multiple elements from its assigned group
        for (int c_offset = threadIdx.x; c_offset < C_per_group; c_offset += blockDim.x) {
            int current_channel = start_channel + c_offset;
            for (int n_offset = n_idx; n_offset < N; n_offset += gridDim.x) {
                for (int d = 0; d < D; ++d) {
                    for (int h = 0; h < H; ++h) {
                        for (int w = 0; w < W; ++w) {
                            int idx = n_offset * C * D * H * W +
                                      current_channel * D * H * W +
                                      d * H * W + h * W + w;
                            float val = input[idx];
                            thread_partial_mean += val;
                            thread_partial_var += val * val;
                        }
                    }
                }
            }
        }

        // Store partial sums in shared memory
        s_mean[threadIdx.x] = thread_partial_mean;
        s_var[threadIdx.x] = thread_partial_var;
        __syncthreads();

        // Perform parallel reduction in shared memory to get total mean and variance
        // This reduction assumes blockDim.x is a power of 2 for optimal performance
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_mean[threadIdx.x] += s_mean[threadIdx.x + s];
                s_var[threadIdx.x] += s_var[threadIdx.x + s];
            }
            __syncthreads();
        }

        float final_mean = 0.0f;
        float final_var = 0.0f;
        if (threadIdx.x == 0) {
            final_mean = s_mean[0] / total_elements_in_group;
            final_var = s_var[0] / total_elements_in_group;
            s_mean[0] = final_mean; // Store final mean for all threads to access
            s_var[0] = final_var;   // Store final var for all threads to access
        }
        __syncthreads();

        // All threads now have access to final_mean and final_var through shared memory

        // Calculate inverse standard deviation
        float inv_std = 1.0f / sqrtf(final_var + 1e-5f);

        // Second pass: normalize the data
        for (int c_offset = threadIdx.x; c_offset < C_per_group; c_offset += blockDim.x) {
            int current_channel = start_channel + c_offset;
            for (int n_offset = n_idx; n_offset < N; n_offset += gridDim.x) {
                for (int d = 0; d < D; ++d) {
                    for (int h = 0; h < H; ++h) {
                        for (int w = 0; w < W; ++w) {
                            int idx = n_offset * C * D * H * W +
                                      current_channel * D * H * W +
                                      d * H * W + h * W + w;
                            float val = input[idx];
                            output[idx] = gamma[current_channel] * ((val - final_mean) * inv_std) + beta[current_channel];
                        }
                    }
                }
            }
        }
    }
}

// Wrapper function to launch the HIP kernel
torch::Tensor conv3d_groupnorm_mean_hip(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta,
                                         int N, int C, int D, int H, int W, int G) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    // Create an output tensor of the same shape as input for normalized data
    auto output = torch::empty_like(input);

    int C_per_group = C / G;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks_x = N; // One block per batch item
    const int num_blocks_y = G; // One block per group

    // Allocate shared memory for mean and variance reduction
    size_t shared_mem_bytes = 2 * block_size * sizeof(float);

    hipLaunchKernelGGL(conv3d_groupnorm_mean_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size),
                       shared_mem_bytes,
                       0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       gamma.data_ptr<float>(),
                       beta.data_ptr<float>(),
                       N, C, D, H, W, G, C_per_group);

    // Final step: calculate the mean across spatial dimensions for each batch item
    // This is a simple reduction along the spatial dimensions for each batch item.
    // It can be done on the CPU for simplicity, as it's a small reduction.
    auto mean_output = torch::empty({N}, input.options());
    for (int n = 0; n < N; ++n) {
        float sum = 0.0f;
        int total_elements_per_batch = C * D * H * W;
        for (int c = 0; c < C; ++c) {
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        int idx = n * C * D * H * W +
                                  c * D * H * W +
                                  d * H * W + h * W + w;
                        sum += output.data_ptr<float>()[idx];
                    }
                }
            }
        }
        mean_output.data_ptr<float>()[n] = sum / total_elements_per_batch;
    }

    return mean_output;
}
"""

conv3d_groupnorm_mean = load_inline(
    name="conv3d_groupnorm_mean",
    cpp_sources=conv3d_groupnorm_mean_cpp_source,
    functions=["conv3d_groupnorm_mean_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        self.group_norm = nn.GroupNorm(num_groups, out_channels).cuda()
        self.gamma = self.group_norm.weight.data.clone().cuda() # Clone weights for direct access
        self.beta = self.group_norm.bias.data.clone().cuda()     # Clone biases for direct access

    def forward(self, x):
        x = self.conv(x)
        N, C, D, H, W = x.shape
        G = self.group_norm.num_groups
        return conv3d_groupnorm_mean.conv3d_groupnorm_mean_hip(x, self.gamma, self.beta, N, C, D, H, W, G)