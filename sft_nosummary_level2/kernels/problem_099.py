import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_gelu_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, sqrtf

// Fused kernel for MatMul, GELU, and Softmax
// This kernel assumes the input tensor 'x' is 2D (N, M) and performs a linear transformation
// to (N, K) using a weight matrix (K, M). Then it applies GELU element-wise and finally
// Softmax along dimension 1 (K).
__global__ void matmul_gelu_softmax_kernel(const float* input, const float* weight, float* output,
                                           int N, int M, int K) {
    // Each block processes one row (batch element) of the output matrix.
    int n_idx = blockIdx.x;

    if (n_idx < N) {
        // Shared memory for reduction in Softmax (sum_exp)
        extern __shared__ float s_sum_exp[];

        // --- Step 1: Perform MatMul (output[n_idx, :] = input[n_idx, :] @ weight.T) ---
        // Initialize partial sum for the current row.
        float thread_partial_sum[K];
        #pragma unroll
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            thread_partial_sum[k_idx] = 0.0f;
        }

        // Each thread computes a part of the dot product for its assigned row.
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            float input_val = input[n_idx * M + m_idx];
            #pragma unroll
            for (int k_idx = 0; k_idx < K; ++k_idx) {
                thread_partial_sum[k_idx] += input_val * weight[k_idx * M + m_idx];
            }
        }

        // Store thread's partial sums into global memory.
        // This step is necessary because we need to apply GELU element-wise.
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            output[n_idx * K + k_idx] = thread_partial_sum[k_idx];
        }
        __syncthreads(); // Ensure all threads have written their partial sums to global memory.

        // --- Step 2: Apply GELU element-wise ---
        // GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        #pragma unroll
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            float val = output[n_idx * K + k_idx];
            val = 0.5f * val * (1.0f + erff(val * INV_SQRT2_F));
            output[n_idx * K + k_idx] = val;
        }
        __syncthreads(); // Ensure GELU results are available for Softmax.

        // --- Step 3: Softmax along dimension 1 (K) ---
        // Find the maximum value for numerical stability.
        float max_val = -FLT_MAX;
        #pragma unroll
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            max_val = fmaxf(max_val, output[n_idx * K + k_idx]);
        }
        __syncthreads(); // Ensure max_val is the same across all threads in the block.

        // Compute exponentials (shifted by max_val for stability).
        float exp_vals[K];
        float sum_exp_local = 0.0f;
        #pragma unroll
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            exp_vals[k_idx] = expf(output[n_idx * K + k_idx] - max_val);
            sum_exp_local += exp_vals[k_idx];
        }

        // Store local sum_exp in shared memory for reduction.
        s_sum_exp[threadIdx.x] = sum_exp_local;
        __syncthreads(); // Ensure all partial sums are in shared memory.

        // Perform parallel reduction in shared memory to get total sum_exp.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_sum_exp[threadIdx.x] += s_sum_exp[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction.
        }

        // Only the first thread in the block writes the final sum_exp to global memory.
        float final_sum_exp = s_sum_exp[0];
        if (threadIdx.x == 0) {
            s_sum_exp[0] = final_sum_exp;
        }
        __syncthreads(); // Ensure final_sum_exp is available to all threads in the block.

        // Compute final Softmax values.
        #pragma unroll
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            output[n_idx * K + k_idx] = exp_vals[k_idx] / final_sum_exp;
        }
    }
}

torch::Tensor matmul_gelu_softmax_hip(torch::Tensor input, torch::Tensor weight) {
    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(weight.is_floating_point(), "Weight tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (N, M)");
    TORCH_CHECK(weight.dim() == 2, "Weight tensor must be 2-dimensional (K, M)");
    TORCH_CHECK(input.size(1) == weight.size(1), "Input feature dimension (M) must match weight input feature dimension (M)");

    int N = input.size(0); // batch_size
    int M = input.size(1); // in_features
    int K = weight.size(0); // out_features

    auto output = torch::empty({N, K}, input.options());

    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = N; // One block per row of the output matrix

    // Calculate shared memory size required for reduction.
    // It needs to be at least block_size * sizeof(float) for the reduction array.
    size_t shared_mem_bytes = block_size * sizeof(float);

    hipLaunchKernelGGL(matmul_gelu_softmax_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, M, K);

    return output;
}
"""

matmul_gelu_softmax = load_inline(
    name="matmul_gelu_softmax",
    cpp_sources=matmul_gelu_softmax_cpp_source,
    functions=["matmul_gelu_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(in_features, out_features).cuda()
        # Store the weight tensor from the linear layer for direct access in the custom kernel
        self.weight_tensor = self.linear.weight
        self.matmul_gelu_softmax = matmul_gelu_softmax

    def forward(self, x):
        # Ensure the input tensor is on the GPU before calling the custom kernel
        if not x.is_cuda:
            x = x.cuda()

        # Call the fused HIP kernel for MatMul, GELU, and Softmax
        return self.matmul_gelu_softmax.matmul_gelu_softmax_hip(x, self.weight_tensor)