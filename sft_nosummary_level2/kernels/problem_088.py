import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for fused GEMM, GroupNorm, Swish, Multiply, and Swish
fused_ops_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf

// Fused kernel for GroupNorm, Swish, Element-wise Multiply, and Swish
// Input: (N, C) tensor, where N is batch_size and C is out_features
// Output: (N, C) tensor
__global__ void fused_groupnorm_swish_mul_swish_kernel(
    const float* gemm_out_ptr, // Input from GEMM (N, C)
    const float* multiply_weight_ptr, // Weight for multiplication (C,)
    float* output_ptr, // Output (N, C)
    int N, int C, int num_groups) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C) {
        int c_idx = idx % C;
        int g_idx = c_idx / (C / num_groups); // Group index
        int local_c_in_group = c_idx % (C / num_groups); // Local channel index within the group

        // Shared memory for reduction (mean and variance)
        extern __shared__ float s_data[];
        float* s_mean = s_data;
        float* s_var = s_data + num_groups;

        // Pass 1: Calculate sum for mean
        float thread_sum = 0.0f;
        for (int n = 0; n < N; ++n) {
            thread_sum += gemm_out_ptr[n * C + c_idx];
        }

        s_mean[g_idx] = thread_sum;
        __syncthreads();

        // Perform parallel reduction in shared memory for mean
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_mean[g_idx] += s_mean[g_idx + s];
            }
            __syncthreads();
        }

        float mean_val = s_mean[0]; // Only the first thread in the block uses this value
        __syncthreads(); // Ensure all threads see the final mean_val

        // Pass 2: Calculate sum of squared differences for variance
        float thread_sum_sq_diff = 0.0f;
        for (int n = 0; n < N; ++n) {
            float val = gemm_out_ptr[n * C + c_idx];
            thread_sum_sq_diff += (val - mean_val) * (val - mean_val);
        }

        s_var[g_idx] = thread_sum_sq_diff;
        __syncthreads();

        // Perform parallel reduction in shared memory for variance
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_var[g_idx] += s_var[g_idx + s];
            }
            __syncthreads();
        }

        float var_val = s_var[0]; // Only the first thread in the block uses this value
        __syncthreads(); // Ensure all threads see the final var_val

        // Calculate inverse standard deviation
        float eps = 1e-5f;
        float inv_std = rsqrtf(var_val / N + eps);

        // Pass 3: Apply GroupNorm, Swish, Element-wise Multiply, and Swish
        float x_val = gemm_out_ptr[idx / C * C + c_idx];
        float group_norm_val = (x_val - mean_val) * inv_std;

        // Swish activation: x * sigmoid(x)
        float swish1_val = group_norm_val * 1.0f / (1.0f + expf(-group_norm_val));

        // Element-wise multiplication
        float mul_val = swish1_val * multiply_weight_ptr[c_idx];

        // Swish activation: x * sigmoid(x)
        float swish2_val = mul_val * 1.0f / (1.0f + expf(-mul_val));

        output_ptr[idx] = swish2_val;
    }
}

torch::Tensor fused_groupnorm_swish_mul_swish_hip(
    torch::Tensor gemm_out,
    torch::Tensor multiply_weight,
    int num_groups) {

    auto N = gemm_out.size(0);
    auto C = gemm_out.size(1);

    if (multiply_weight.dim() != 1 || multiply_weight.size(0) != C) {
        AT_ERROR("multiply_weight must be a 1D tensor of size equal to out_features.");
    }

    auto output = torch::empty_like(gemm_out);

    const int total_elements = N * C;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Allocate shared memory for reduction (mean and variance)
    size_t shared_mem_bytes = 2 * num_groups * sizeof(float);

    hipLaunchKernelGGL(fused_groupnorm_swish_mul_swish_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       shared_mem_bytes,
                       0,
                       gemm_out.data_ptr<float>(),
                       multiply_weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C, num_groups);

    return output;
}
"""

fused_ops = load_inline(
    name="fused_groupnorm_swish_mul_swish",
    cpp_sources=fused_ops_cpp_source,
    functions=["fused_groupnorm_swish_mul_swish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features).cuda()
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape)).cuda()
        self.num_groups = num_groups
        self.fused_ops = fused_ops

    def forward(self, x):
        # (batch_size, in_features) -> (batch_size, out_features)
        x = self.gemm(x)
        # Call the fused HIP kernel for GroupNorm, Swish, Multiply, and Swish
        return self.fused_ops.fused_groupnorm_swish_mul_swish_hip(x, self.multiply_weight, self.num_groups)