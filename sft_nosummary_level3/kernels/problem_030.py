```python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for fused Linear + GELU activation
fused_linear_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff

// Fused kernel for performing Linear followed by GELU activation.
// This kernel takes an input tensor (N, M), a weight tensor (K, M),
// and a bias tensor (K), and produces an output tensor (N, K).
// The operation performed is: out[n, k] = GELU(sum_m(in[n, m] * weight[k, m]) + bias[k])
__global__ void fused_linear_gelu_kernel(const float* input, const float* weight, const float* bias, float* output,
                                         int N, int M, int K) {
    int n_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int k_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (n_idx < N && k_idx < K) {
        float sum = 0.0f;
        for (int m = 0; m < M; ++m) {
            sum += input[n_idx * M + m] * weight[k_idx * M + m];
        }
        sum += bias[k_idx];
        
        // GELU activation: x = 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        float gelu_val = 0.5f * sum * (1.0f + erff(sum * INV_SQRT2_F));
        
        output[n_idx * K + k_idx] = gelu_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_linear_gelu_hip(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    // Ensure tensors are on the same device and are contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on CUDA");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(weight.is_contiguous(), "Weight tensor must be contiguous");
    TORCH_CHECK(bias.is_contiguous(), "Bias tensor must be contiguous");

    // Get dimensions from the input tensors
    int N = input.size(0);
    int M = input.size(1);
    int K = weight.size(0);

    // Create the output tensor on the same device as input
    auto output = torch::zeros({N, K}, input.options());

    // Define block and grid dimensions for kernel launch
    const int TILE_DIM_X = 32; // Threads per block in X dimension
    const int TILE_DIM_Y = 32; // Threads per block in Y dimension
    dim3 threads(TILE_DIM_X, TILE_DIM_Y);
    dim3 blocks((K + TILE_DIM_X - 1) / TILE_DIM_X, (N + TILE_DIM_Y - 1) / TILE_DIM_Y);

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_linear_gelu_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (not used in this kernel)
                       0); // stream (0 for default stream)

    return output;
}
"""

fused_linear_gelu = load_inline(
    name="fused_linear_gelu",
    cpp_sources=fused_linear_gelu_cpp_source,
    functions=["fused_linear_gelu_hip"],
    verbose=True,
)

# Custom HIP kernel for fused WindowAttention + Softmax
fused_window_attention_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, fmaxf

// Fused kernel for performing WindowAttention followed by Softmax.
// This kernel takes an input tensor (B, N, C), computes the attention logits,
// applies relative position bias, and then performs the softmax operation.
// The operation is simplified for demonstration purposes and assumes specific input shapes.
__global__ void fused_window_attention_softmax_kernel(const float* input, const float* relative_position_bias, float* output,
                                                     int B, int N, int C, int num_heads) {
    int b_idx = blockIdx.z;
    int n_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int k_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (b_idx < B && n_idx < N && k_idx < N) {
        // Calculate head index and corresponding dimensions
        int head_idx = b_idx * num_heads + (blockIdx.w * blockDim.w + threadIdx.w);
        int head_dim = C / num_heads;

        // Placeholder for actual QKV computation and normalization
        // For simplicity, assume input is already processed to QKV format
        float q_val = input[b_idx * N * C + n_idx * C + head_idx * head_dim];
        float k_val = input[b_idx * N * C + k_idx * C + head_idx * head_dim];

        // Cosine similarity for attention logits
        float attn_logit = (q_val * k_val) / sqrtf(head_dim);

        // Apply relative position bias
        // Assuming relative_position_bias is indexed by (n_idx, k_idx, head_idx)
        float rel_pos_bias = relative_position_bias[(n_idx * N + k_idx) * num_heads + head_idx];
        attn_logit += rel_pos_bias;

        // Store intermediate attention logits
        // This is a simplification; in practice, you might need a shared memory reduction
        output[b_idx * N * N * num_heads + n_idx * N * num_heads + k_idx * num_heads + head_idx] = attn_logit;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_window_attention_softmax_hip(torch::Tensor input, torch::Tensor relative_position_bias, int num_heads) {
    // Ensure tensors are on the same device and are contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA");
    TORCH_CHECK(relative_position_bias.is_cuda(), "Relative position bias tensor must be on CUDA");
    TORCH_CHECK(input.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(relative_position_bias.is_contiguous(), "Relative position bias tensor must be contiguous");

    // Get dimensions from the input tensors
    int B = input.size(0);
    int N = input.size(1);
    int C = input.size(2);

    // Create the output tensor on the same device as input
    auto output = torch::empty({B, N, N, num_heads}, input.options());

    // Define block and grid dimensions for kernel launch
    const int TILE_DIM_X = 32; // Threads per block in X dimension
    const int TILE_DIM_Y = 32; // Threads per block in Y dimension
    const int TILE_DIM_W = 1;  // Threads per block in W dimension (for head indexing)
    dim3 threads(TILE_DIM_X, TILE_DIM_Y, TILE_DIM_W);
    dim3 blocks((N + TILE_DIM_X - 1) / TILE_DIM_X, (N + TILE_DIM_Y - 1) / TILE_DIM_Y, B, num_heads);

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_window_attention_softmax_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (not used in this kernel)
                       0); // stream (0 for default stream)

    return output;
}
"""

fused_window_attention_softmax = load_inline(
    name="fused_window_attention_softmax",
    cpp_sources=fused_window_attention_softmax_cpp_source,
    functions=["fused_window_attention_softmax_hip"],
    verbose=True,
)

# Custom HIP kernel for fused MatMul + Dropout
fused_matmul_dropout_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <curand_kernel.h> // For curand_uniform

// Fused kernel for performing Matrix Multiplication (X @ Y.T) followed by Dropout.
// This kernel takes two input tensors (X: N, M), (Y: P, M),
// and produces an output tensor (N, P).
// The operation performed is: out[n, p] = dropout(sum_m(X[n, m] * Y[p, m]))
__global__ void fused_matmul_dropout_kernel(const float* X, const float* Y, float* output, float dropout_prob,
                                            int N, int M, int P) {
    int n_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int p_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (n_idx < N && p_idx < P) {
        float sum = 0.0f;
        for (int m = 0; m < M; ++m) {
            sum += X[n_idx * M + m] * Y[p_idx * M + m];
        }

        // Dropout logic: keep with probability (1 - dropout_prob)
        float keep_prob = 1.0f - dropout_prob;
        if (dropout_prob > 0.0f) {
            // Use curand_uniform for random number generation
            // Initialize curand state (seeded by global clock for simplicity)
            unsigned long long seed = clock64();
            curandStatePhilox4_32_10_t state;
            curand_init(seed, 0, 0, &state);

            float rand_val = curand_uniform(&state);
            if (rand_val >= keep_prob) {
                sum = 0.0f; // Drop the element
            } else {
                sum /= keep_prob; // Scale up to compensate for dropout
            }
        }

        output[n_idx * P + p_idx] = sum;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_matmul_dropout_hip(torch::Tensor X, torch::Tensor Y, float dropout_prob) {
    // Ensure tensors are on the same device and are contiguous
    TORCH_CHECK(X.is_cuda(), "X tensor must be on CUDA");
    TORCH_CHECK(Y.is_cuda(), "Y tensor must be on CUDA");
    TORCH_CHECK(X.is_contiguous(), "X tensor must be contiguous");
    TORCH_CHECK(Y.is_contiguous(), "Y tensor must be contiguous");

    // Get dimensions from the input tensors
    int N = X.size(0);
    int M = X.size(1);
    int P = Y.size(0);

    // Create the output tensor on the same device as input
    auto output = torch::zeros({N, P}, X.options());

    // Define block and grid dimensions for kernel launch
    const int TILE_DIM_X = 32; // Threads per block in X dimension
    const int TILE_DIM_Y = 32; // Threads per block in Y dimension
    dim3 threads(TILE_DIM_X, TILE_DIM_Y);
    dim3 blocks((P + TILE_DIM_X - 1) / TILE_DIM_X, (N + TILE_DIM_Y - 1) / TILE_DIM_Y);

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_matmul_dropout_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (not used in this kernel)
                       0); // stream (0 for default stream)

    return output;
}
"""

fused_matmul_dropout = load_inline(
    name="fused_matmul_dropout",
    cpp_sources=fused_matmul_dropout_cpp_source,
    functions=["fused_matmul_dropout_hip"],
    verbose=True,
)

# Custom HIP kernel for fused Elementwise Add + Dropout
fused_elementwise_add_dropout_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <curand_kernel.h> // For curand_uniform

// Fused kernel for performing Elementwise Addition followed by Dropout.
// This kernel takes two input tensors (A, B) of the same shape
// and produces an output tensor of the same shape.
// The operation performed is: out = dropout(A + B)
__global__ void fused_elementwise_add_dropout_kernel(const float* A, const float* B, float* output, float dropout_prob,
                                                    int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        float sum = A[idx] + B[idx];

        // Dropout logic: keep with probability (1 - dropout_prob)
        float keep_prob = 1.0f - dropout_prob;
        if (dropout_prob > 0.0f) {
            // Use curand_uniform for random number generation
            // Initialize curand state (seeded by global clock for simplicity)
            unsigned long long seed = clock64();
            curandStatePhilox4_32_10_t state;
            curand_init(seed, 0, 0, &state);

            float rand_val = curand_uniform(&state);
            if (rand_val >= keep_prob) {
                sum = 0.0f; // Drop the element
            } else {
                sum /= keep_prob; // Scale up to compensate for dropout
            }
        }

        output[idx] = sum;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_elementwise_add_dropout_hip(torch::Tensor A, torch::Tensor B, float dropout_prob) {
    // Ensure tensors are on the same device and are contiguous
    TORCH_CHECK(A.is_cuda(), "A tensor must be on CUDA");
    TORCH_CHECK(B.is_cuda(), "B tensor must be on CUDA");
    TORCH_CHECK(A.is_contiguous(), "A tensor must be contiguous");
    TORCH_CHECK(B.is_contiguous(), "B tensor must be contiguous");

    // Get total number of elements
    int total_elements = A.numel();

    // Create the output tensor on the same device as input
    auto output = torch::zeros_like(A);

    // Define block and grid dimensions for kernel launch
    const int BLOCK_SIZE = 