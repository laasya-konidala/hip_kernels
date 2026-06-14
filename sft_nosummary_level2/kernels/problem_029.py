import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_mish_mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf

// Define M_SQRT2F if not already defined (1.0f / sqrtf(2.0f))
#ifndef M_SQRT2F
#define M_SQRT2F 0.7071067811865475f
#endif

__device__ float mish_activation(float x) {
    // Mish(x) = x * tanh(softplus(x))
    // softplus(x) = log(1 + exp(x))
    return x * tanhf(logf(1.0f + expf(x)));
}

__global__ void fused_matmul_mish_mish_kernel(
    const float* A, const float* B, float* C,
    int M, int N, int K) {

    // Block index
    int block_idx_x = blockIdx.x;
    int block_idx_y = blockIdx.y;

    // Thread index within the block
    int thread_idx_x = threadIdx.x;
    int thread_idx_y = threadIdx.y;

    // Block dimensions
    const int TILE_DIM_X = 16; // Threads per block in X dimension
    const int TILE_DIM_Y = 16; // Threads per block in Y dimension

    // Shared memory for tiles of A and B
    __shared__ float sh_A[TILE_DIM_Y][TILE_DIM_X];
    __shared__ float sh_B[TILE_DIM_Y][TILE_DIM_X];

    // Accumulator for the C element
    float C_val = 0.0f;

    // Global row and column indices for the C matrix element
    int C_row_global = block_idx_y * TILE_DIM_Y + thread_idx_y;
    int C_col_global = block_idx_x * TILE_DIM_X + thread_idx_x;

    // Loop over K dimension (inner product dimension)
    for (int k_idx = 0; k_idx < K; k_idx += TILE_DIM_X) {
        // Load a tile of A into shared memory (sh_A)
        // Each thread loads one element from global memory A
        if (C_row_global < M && (k_idx + thread_idx_x) < K) {
            sh_A[thread_idx_y][thread_idx_x] = A[C_row_global * K + (k_idx + thread_idx_x)];
        } else {
            sh_A[thread_idx_y][thread_idx_x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Load a tile of B into shared memory (sh_B)
        // Each thread loads one element from global memory B
        if ((k_idx + thread_idx_y) < K && C_col_global < N) {
            sh_B[thread_idx_y][thread_idx_x] = B[(k_idx + thread_idx_y) * N + C_col_global];
        } else {
            sh_B[thread_idx_y][thread_idx_x] = 0.0f; // Pad with zeros if out of bounds
        }

        __syncthreads(); // Synchronize to ensure all shared memory loads are complete

        // Perform tiled matrix multiplication using shared memory
        // Each thread computes its contribution to the C element
        for (int t = 0; t < TILE_DIM_X; ++t) {
            C_val += sh_A[thread_idx_y][t] * sh_B[t][thread_idx_x];
        }

        __syncthreads(); // Synchronize before loading the next tile
    }

    // Apply Mish activation function twice
    C_val = mish_activation(mish_activation(C_val));

    // Write the final result to global memory C, but only if within bounds
    if (C_row_global < M && C_col_global < N) {
        C[C_row_global * N + C_col_global] = C_val;
    }
}

torch::Tensor fused_matmul_mish_mish_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure inputs are on CUDA device and are float32
    A = A.to(torch::kCUDA).to(torch::kFloat);
    B = B.to(torch::kCUDA).to(torch::kFloat);

    // Get dimensions from the input tensors
    int M = A.size(0); // Rows of A
    int K = A.size(1); // Columns of A, Rows of B
    int N = B.size(1); // Columns of B

    // Create the output tensor C with shape (M, N)
    auto C = torch::empty({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    const int TILE_DIM_X = 16; // Threads per block in X dimension
    const int TILE_DIM_Y = 16; // Threads per block in Y dimension

    dim3 block_dims(TILE_DIM_X, TILE_DIM_Y);
    dim3 grid_dims(
        (N + TILE_DIM_X - 1) / TILE_DIM_X, // Number of blocks in X direction
        (M + TILE_DIM_Y - 1) / TILE_DIM_Y  // Number of blocks in Y direction
    );

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_matmul_mish_mish_kernel,
                       grid_dims,
                       block_dims,
                       0, // shared memory size (0 because shared memory is statically allocated)
                       0  // stream (0 for default stream)
    );

    return C;
}
"""

fused_matmul_mish_mish = load_inline(
    name="fused_matmul_mish_mish",
    cpp_sources=matmul_mish_mish_cpp_source,
    functions=["fused_matmul_mish_mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device
        self.linear = nn.Linear(in_features, out_features).cuda()
        # Store the loaded inline extension
        self.fused_matmul_mish_mish = fused_matmul_mish_mish

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device
        if not x.is_cuda:
            x = x.cuda()

        # Extract weights and bias from the linear layer
        weight = self.linear.weight
        bias = self.linear.bias

        # Perform the fused matrix multiplication and double Mish activation
        # The linear layer operation can be expressed as: x @ weight.T + bias
        # We need to ensure the input x is (batch_size, in_features) and weight is (out_features, in_features)
        # The kernel expects (M, K) @ (K, N) -> (M, N), so we pass x and weight directly.
        return self.fused_matmul_mish_mish.fused_matmul_mish_mish_hip(x, weight)