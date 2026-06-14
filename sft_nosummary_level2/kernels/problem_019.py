import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_gelu_group_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff

// Fused kernel for GELU activation and Group Normalization.
// This kernel takes the output of a transposed convolution (N, C, H, W),
// applies GELU element-wise, then normalizes each group across N, H, W dimensions.
__global__ void conv_transpose_gelu_group_norm_kernel(
    const float* conv_out_ptr, float* gelu_out_ptr, float* norm_out_ptr,
    float* gamma_ptr, float* beta_ptr,
    int N, int C, int H, int W, int num_groups) {

    int total_elements = N * C * H * W;
    int elements_per_group = C / num_groups;
    int group_size = N * H * W;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Calculate global index for N, C, H, W
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (C * H * W);

        // 1. Apply GELU activation
        float val = conv_out_ptr[idx];
        // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
        val = 0.5f * val * (1.0f + erff(val * 0.70710678118f)); 
        gelu_out_ptr[idx] = val;

        // 2. Group Normalization
        // Determine the group ID for the current channel
        int group_id = c / elements_per_group;
        int group_offset = group_id * elements_per_group;

        // Shared memory for reduction (sum and sum_sq) within the block
        extern __shared__ float s_data[];
        float* s_sum = s_data;
        float* s_sum_sq = s_data + blockDim.x;

        // Initialize thread-local partial sums for the current group
        float thread_partial_sum = 0.0f;
        float thread_partial_sum_sq = 0.0f;
        for (int i = n * H * W + h * W + w; i < group_size; i += gridDim.x * blockDim.x) {
            thread_partial_sum += val;
            thread_partial_sum_sq += val * val;
        }

        // Store thread-local sums in shared memory
        s_sum[threadIdx.x] = thread_partial_sum;
        s_sum_sq[threadIdx.x] = thread_partial_sum_sq;
        __syncthreads();

        // Perform parallel reduction in shared memory
        // This loop assumes blockDim.x is a power of 2 for optimal performance
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
                s_sum_sq[threadIdx.x] += s_sum_sq[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Only the first thread in the block calculates final mean and variance
        // and stores them in shared memory for all threads to access.
        if (threadIdx.x == 0) {
            float mean = s_sum[0] / group_size;
            float var = s_sum_sq[0] / group_size - mean * mean;
            s_sum[0] = mean;
            s_sum_sq[0] = rsqrtf(var + 1e-5f); // 1e-5f is a small epsilon for numerical stability
        }
        __syncthreads();

        // All threads read the final mean and variance from shared memory
        float mean = s_sum[0];
        float var_inv_sqrt = s_sum_sq[0];

        // Apply normalization and affine transformation
        float x_centered = (val - mean) * var_inv_sqrt;
        int gamma_beta_idx = c - group_offset;
        norm_out_ptr[idx] = x_centered * gamma_ptr[gamma_beta_idx] + beta_ptr[gamma_beta_idx];
    }
}

torch::Tensor conv_transpose_gelu_group_norm_hip(
    torch::Tensor conv_out, torch::Tensor gamma, torch::Tensor beta, int num_groups) {

    auto N = conv_out.size(0);
    auto C = conv_out.size(1);
    auto H = conv_out.size(2);
    auto W = conv_out.size(3);

    auto gelu_out = torch::empty_like(conv_out);
    auto norm_out = torch::empty_like(conv_out);

    const int block_size = 256; // A common block size, adjust for optimal performance
    const int total_elements = N * C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Allocate shared memory size dynamically based on block_size
    size_t shared_mem_bytes = 2 * block_size * sizeof(float);

    hipLaunchKernelGGL(conv_transpose_gelu_group_norm_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       conv_out.data_ptr<float>(), gelu_out.data_ptr<float>(), norm_out.data_ptr<float>(),
                       gamma.data_ptr<float>(), beta.data_ptr<float>(),
                       N, C, H, W, num_groups);

    return norm_out;
}
"""

conv_transpose_gelu_group_norm = load_inline(
    name="conv_transpose_gelu_group_norm",
    cpp_sources=conv_transpose_gelu_group_norm_cpp_source,
    functions=["conv_transpose_gelu_group_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels)
        
        # Store gamma and beta parameters for the fused kernel
        self.gamma = self.group_norm.weight
        self.beta = self.group_norm.bias
        
        # Load the fused HIP kernel
        self.fused_op = conv_transpose_gelu_group_norm

    def forward(self, x):
        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Call the fused HIP kernel for GELU and GroupNorm
        return self.fused_op.conv_transpose_gelu_group_norm_hip(x, self.gamma, self.beta, self.group_norm.num_groups)