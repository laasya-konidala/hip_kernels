import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_layer_norm_gelu_scaling_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, sqrtf

// Fused kernel for LayerNorm, GELU activation, and scaling.
// This kernel operates on a 5D tensor (N, C, D, H, W).
// It computes the mean and variance over the (C, D, H, W) dimensions for each (N) batch item.
// Then it normalizes, applies GELU, and scales the output.
__global__ void conv_transpose_layer_norm_gelu_scaling_kernel(
    const float* input, float* output,
    float* running_mean, float* running_var,
    float eps, float scaling_factor,
    int N, int C, int D, int H, int W) {

    // Each thread processes one batch item (N dimension)
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (n_idx < N) {
        // Offset for the current batch item in the input and output tensors
        long long offset = n_idx * (long long)C * D * H * W;

        // Shared memory for reduction (mean and var).
        // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
        extern __shared__ float s_data[];

        // --- Pass 1: Calculate sum for mean ---
        float thread_sum = 0.0f;
        for (int c = 0; c < C; ++c) {
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        thread_sum += input[offset + (long long)c * D * H * W + (long long)d * H * W + (long long)h * W + w];
                    }
                }
            }
        }

        s_data[threadIdx.x] = thread_sum;
        __syncthreads();

        // Perform parallel reduction in shared memory to get total sum
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float mean_val;
        if (threadIdx.x == 0) {
            mean_val = s_data[0] / (C * D * H * W);
            s_data[0] = mean_val; // Store the computed mean in shared memory for all threads to access
        }
        __syncthreads();
        mean_val = s_data[0]; // All threads read the mean from shared memory

        // --- Pass 2: Calculate sum of squared differences for variance ---
        float thread_sum_sq_diff = 0.0f;
        for (int c = 0; c < C; ++c) {
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        float val = input[offset + (long long)c * D * H * W + (long long)d * H * W + (long long)h * W + w];
                        thread_sum_sq_diff += (val - mean_val) * (val - mean_val);
                    }
                }
            }
        }

        s_data[threadIdx.x] = thread_sum_sq_diff; // Overwrite previous sum with sum_sq_diff
        __syncthreads();

        // Perform parallel reduction in shared memory to get total sum of squared differences
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float var_val;
        if (threadIdx.x == 0) {
            var_val = s_data[0] / (C * D * H * W);
            s_data[0] = var_val; // Store the computed variance in shared memory for all threads to access
        }
        __syncthreads();
        var_val = s_data[0]; // All threads read the variance from shared memory

        // --- Pass 3: Normalize, apply GELU, and scale ---
        float inv_std = 1.0f / sqrtf(var_val + eps);
        for (int c = 0; c < C; ++c) {
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        float val = input[offset + (long long)c * D * H * W + (long long)d * H * W + (long long)h * W + w];
                        float normalized_val = (val - mean_val) * inv_std;
                        // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
                        float gelu_val = 0.5f * normalized_val * (1.0f + erff(normalized_val / 1.41421356237f));
                        output[offset + (long long)c * D * H * W + (long long)d * H * W + (long long)h * W + w] = gelu_val * scaling_factor;
                    }
                }
            }
        }
    }
}

torch::Tensor conv_transpose_layer_norm_gelu_scaling_hip(
    torch::Tensor input,
    float eps,
    float scaling_factor) {

    // Ensure input is on CUDA device
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get dimensions of the input tensor
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create output tensor with the same shape and options as input
    auto output = torch::empty_like(input);

    // Create temporary tensors for running_mean and running_var (not used in inference, but required for signature)
    auto running_mean = torch::empty(C);
    auto running_var = torch::empty(C);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = N;   // One block per batch item

    // Calculate shared memory size needed for reduction (2 * block_size * sizeof(float))
    // This is for two passes: one for sum, one for sum_sq_diff
    const int shared_mem_bytes = 2 * block_size * sizeof(float);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_transpose_layer_norm_gelu_scaling_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       running_mean.data_ptr<float>(),
                       running_var.data_ptr<float>(),
                       eps,
                       scaling_factor,
                       N, C, D, H, W);

    return output;
}
"""

conv_transpose_layer_norm_gelu_scaling = load_inline(
    name="conv_transpose_layer_norm_gelu_scaling",
    cpp_sources=conv_transpose_layer_norm_gelu_scaling_cpp_source,
    functions=["conv_transpose_layer_norm_gelu_scaling_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super(ModelNew, self).__init__()
        # Initialize ConvTranspose3d and move it to CUDA
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias).cuda()
        
        # Store other parameters for the fused kernel
        self.eps = eps
        self.scaling_factor = scaling_factor
        
        # Load the fused HIP kernel
        self.fused_op = conv_transpose_layer_norm_gelu_scaling

    def forward(self, x):
        # Ensure input is on CUDA device
        if not x.is_cuda():
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for LayerNorm, GELU, and Scaling
        return self.fused_op.conv_transpose_layer_norm_gelu_scaling_hip(x, self.eps, self.scaling_factor)