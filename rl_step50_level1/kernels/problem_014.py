import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_upper_triangular_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void matmul_upper_triangular_kernel(const float* A, const float* B, float* C, int N) {
    // Calculate global row and column index for the output matrix C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we are within the matrix dimensions
    if (row < N && col < N) {
        // If the current element is in the lower triangle (row > col),
        // it should be zero. We explicitly set it to zero and return,
        // avoiding unnecessary computation.
        if (row > col) {
            C[row * N + col] = 0.0f;
            return;
        }

        // Initialize sum for the dot product
        float sum = 0.0f;
        
        // Perform the dot product for C[row][col]
        // C[row][col] = sum_k (A[row][k] * B[k][col])
        // Since A is upper triangular, A[row][k] = 0 if k < row.
        // Since B is upper triangular, B[k][col] = 0 if k > col.
        // Therefore, the non-zero contributions for k are only when row <= k <= col.
        for (int k = row; k <= col; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        
        // Store the result in the output matrix C
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_upper_triangular_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get the dimension N from the input tensors (assuming square matrices of size N x N)
    int N = A.size(0);

    // Create the output tensor C, initialized to zeros, on the same device and with the same data type as A
    auto C = torch::zeros_like(A);

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover the entire N x N matrix
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, 
                    (N + block_size.y - 1) / block_size.y ); 

    // Launch the HIP kernel
    // The kernel expects raw pointers to float data, so we use data_ptr<float>()
    matmul_upper_triangular_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(), 
        B.data_ptr<float>(), 
        C.data_ptr<float>(), 
        N
    );

    return C;
}
"""

matmul_upper_triangular = load_inline(
    name="matmul_upper_triangular",
    cpp_sources=matmul_upper_triangular_cpp_source,
    functions=["matmul_upper_triangular_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_upper_triangular = matmul_upper_triangular

    def forward(self, A, B):
        return self.matmul_upper_triangular.matmul_upper_triangular_hip(A, B)