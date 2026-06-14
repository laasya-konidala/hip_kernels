import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_small_k_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void matmul_small_k_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block index
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Thread index within the block
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Global row and column for the C matrix element this thread will compute
    int C_global_row = blockRow * blockDim.y + threadRow;
    int C_global_col = blockCol * blockDim.x + threadCol;

    // Accumulator for the C[C_global_row][C_global_col] element
    float C_value = 0.0f;

    // Each thread computes one element of the C matrix.
    // C[C_global_row][C_global_col] = sum_k (A[C_global_row][k] * B[k][C_global_col])
    // The loop iterates K times, which is the dimension being contracted.
    for (int k_idx = 0; k_idx < K; ++k_idx) {
        // Access A[C_global_row][k_idx]
        // Access B[k_idx][C_global_col]
        C_value += A[C_global_row * K + k_idx] * B[k_idx * N + C_global_col];
    }

    // Store the accumulated result in the C matrix
    if (C_global_row < M && C_global_col < N) {
        C[C_global_row * N + C_global_col] = C_value;
    }
}

torch::Tensor matmul_small_k_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0); // Rows of A
    int K = A.size(1); // Columns of A, Rows of B (inner dimension)
    int N = B.size(1); // Columns of B

    // Create the output tensor C with shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 16x16 thread block is a common choice for matrix operations
    const int BLOCK_SIZE_X = 16; // Threads per block in X dimension
    const int BLOCK_SIZE_Y = 16; // Threads per block in Y dimension

    dim3 block_dim(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid_dim(
        (N + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, // Number of blocks in X (for N columns)
        (M + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y  // Number of blocks in Y (for M rows)
    );

    // Launch the HIP kernel
    matmul_small_k_kernel<<<grid_dim, block_dim>>>(
        A.data_ptr<float>(), // Pointer to A data
        B.data_ptr<float>(), // Pointer to B data
        C.data_ptr<float>(), // Pointer to C data
        M, K, N               // Dimensions passed to the kernel
    );

    return C;
}
"""

matmul_small_k = load_inline(
    name="matmul_small_k",
    cpp_sources=matmul_small_k_cpp_source,
    functions=["matmul_small_k_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_small_k = matmul_small_k

    def forward(self, A, B):
        return self.matmul_small_k.matmul_small_k_hip(A, B)