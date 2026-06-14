import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_symmetric_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void matmul_symmetric_kernel(const float* A, const float* B, float* C, int N) {
    // Calculate global row and column index for the output matrix C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we are within the matrix dimensions
    if (row < N && col < N) {
        float sum = 0.0f;
        // Perform the dot product for C[row][col]
        // C[row][col] = sum_k (A[row][k] * B[k][col])
        // Since B is symmetric, B[k][col] = B[col][k]
        // We can optimize the access pattern for shared memory and coalesced global memory reads.
        for (int k = 0; k < N; ++k) {
            // Access A[row][k] and B[col][k] (which is B[k][col] due to symmetry)
            sum += A[row * N + k] * B[col * N + k];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_symmetric_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the GPU
    if (!A.is_cuda()) {
        A = A.cuda();
    }
    if (!B.is_cuda()) {
        B = B.cuda();
    }

    // Get the dimension N from the input tensors
    int N = A.size(0);

    // Create the output tensor C, initialized to zeros, with the same options (dtype, device) as A
    auto C = torch::zeros_like(A);

    // Define block and grid dimensions for a 2D kernel launch
    // Using a 16x16 thread block is a common choice for matrix operations
    dim3 block_size(16, 16); 
    // Calculate grid dimensions to cover the entire N x N matrix
    dim3 grid_size((N + block_size.x - 1) / block_size.x, (N + block_size.y - 1) / block_size.y);

    // Launch the HIP kernel
    matmul_symmetric_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),     // Pointer to the data of matrix A
        B.data_ptr<float>(),    // Pointer to the data of matrix B
        C.data_ptr<float>(),    // Pointer to the data of the output matrix C
        N                      // Dimension N
    );

    return C;
}
"""

matmul_symmetric = load_inline(
    name="matmul_symmetric",
    cpp_sources=matmul_symmetric_cpp_source,
    functions=["matmul_symmetric_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_symmetric = matmul_symmetric

    def forward(self, A, B):
        return self.matmul_symmetric.matmul_symmetric_hip(A, B)