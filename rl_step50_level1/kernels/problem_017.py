import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_transposed_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void matmul_transposed_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block index
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Thread index within the block
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Global row and column for the C matrix
    int C_row = blockRow * blockDim.y + threadRow;
    int C_col = blockCol * blockDim.x + threadCol;

    // Accumulator for the C[C_row][C_col] element
    float C_value = 0.0f;

    // Each thread computes one element of the C matrix
    if (C_row < M && C_col < N) {
        // Perform the dot product for C[C_row][C_col]
        // C[C_row][C_col] = sum_k (A[C_row][k] * B[k][C_col])
        // Since B is transposed, B[k][C_col] is B[C_col][k]
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            C_value += A[C_row * K + k_idx] * B[C_col * K + k_idx];
        }
        C[C_row * N + C_col] = C_value;
    }
}

torch::Tensor matmul_transposed_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the GPU
    if (!A.is_cuda()) {
        A = A.cuda();
    }
    if (!B.is_cuda()) {
        B = B.cuda();
    }

    // Get dimensions from the input tensors
    int M = A.size(0); // Rows of A
    int K = A.size(1); // Columns of A, also rows of B (before transpose)
    int N = B.size(0); // Columns of B (before transpose)

    // Create the output tensor C with shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 16x16 thread block is a common choice for matrix operations
    const int BLOCK_SIZE_X = 16; // Threads per block in X dimension
    const int BLOCK_SIZE_Y = 16; // Threads per block in Y dimension

    dim3 block_dim(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid_dim(
        (N + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, // Number of blocks in X
        (M + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y  // Number of blocks in Y
    );

    // Launch the HIP kernel
    matmul_transposed_kernel<<<grid_dim, block_dim>>>(
        A.data_ptr<float>(),     // Pointer to A data
        B.data_ptr<float>(),    // Pointer to B data (transposed)
        C.data_ptr<float>(),    // Pointer to C data
        M, K, N                 // Dimensions
    );

    return C;
}
"""

matmul_transposed = load_inline(
    name="matmul_transposed",
    cpp_sources=matmul_transposed_cpp_source,
    functions=["matmul_transposed_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_transposed = matmul_transposed

    def forward(self, A, B):
        return self.matmul_transposed.matmul_transposed_hip(A, B)