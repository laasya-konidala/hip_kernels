import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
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
    float Cvalue = 0.0f;

    // Each thread computes one element of the C matrix.
    // The computation is divided into K steps, where each step involves
    // a dot product of a row from A and a column from B.
    // A[C_global_row][k] * B[k][C_global_col]
    for (int k_idx = 0; k_idx < K; ++k_idx) {
        // Access A[C_global_row][k_idx] and B[k_idx][C_global_col]
        // A is M x K, B is K x N
        // A is stored in row-major order, B is stored in row-major order
        float Avalue = A[C_global_row * K + k_idx];
        float Bvalue = B[k_idx * N + C_global_col];
        Cvalue += Avalue * Bvalue;
    }

    // Store the accumulated result in the C matrix
    // C is M x N, stored in row-major order
    if (C_global_row < M && C_global_col < N) {
        C[C_global_row * N + C_global_col] = Cvalue;
    }
}

torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the GPU
    if (!A.is_cuda()) {
        A = A.cuda();
    }
    if (!B.is_cuda()) {
        B = B.cuda();
    }

    // Get dimensions from the input tensors
    int M = A.size(0); // rows of A
    int K = A.size(1); // cols of A, rows of B
    int N = B.size(1); // cols of B

    // Create the output tensor C with shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Each thread block will compute a 16x16 tile of the C matrix
    const int TILE_DIM = 16;
    dim3 block_dim(TILE_DIM, TILE_DIM); 
    dim3 grid_dim(
        (N + TILE_DIM - 1) / TILE_DIM, // Number of blocks in X-direction (columns of C)
        (M + TILE_DIM - 1) / TILE_DIM  // Number of blocks in Y-direction (rows of C)
    );

    // Launch the HIP kernel
    matmul_kernel<<<grid_dim, block_dim>>>(
        A.data_ptr<float>(), // Pointer to A data
        B.data_ptr<float>(), // Pointer to B data
        C.data_ptr<float>(), // Pointer to C data
        M, K, N               // Dimensions passed to the kernel
    );

    return C;
}
"""

matmul_hip_extension = load_inline(
    name="matmul_hip_extension",
    cpp_sources=matmul_cpp_source,
    functions=["matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_hip_extension = matmul_hip_extension

    def forward(self, A, B):
        return self.matmul_hip_extension.matmul_hip(A, B)