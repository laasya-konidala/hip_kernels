import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for matrix multiplication of lower triangular matrices
# This kernel assumes A and B are lower triangular and produces a lower triangular output.
# It only computes the elements of the output matrix C that are in the lower triangle,
# effectively ignoring the upper triangle.
lower_triangular_matmul_cpp_source = """
#include <hip/hip_runtime.h>

// Kernel for matrix multiplication of lower triangular matrices.
// It only computes the lower triangular part of the output.
__global__ void lower_triangular_matmul_kernel(const float* A, const float* B, float* C, int N) {
    // Calculate global row and column index for the current thread
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if the current thread is within the matrix bounds
    if (row < N && col < N) {
        // Only compute elements in the lower triangle (row >= col)
        if (row >= col) {
            float sum = 0.0f;
            // Perform the dot product for C[row][col]
            // C[row][col] = sum_k (A[row][k] * B[k][col])
            // Since A is lower triangular, A[row][k] = 0 if k > row.
            // Since B is lower triangular, B[k][col] = 0 if k < col.
            // Therefore, the non-zero contributions for k are only when col <= k <= row.
            for (int k = col; k <= row; ++k) {
                sum += A[row * N + k] * B[k * N + col];
            }
            C[row * N + col] = sum;
        }
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor lower_triangular_matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get the dimension N from the input tensors (assuming square matrices of size N x N)
    int N = A.size(0);

    // Create the output tensor C, initialized to zeros, on the same device as A
    auto C = torch::zeros_like(A);

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover the entire N x N matrix
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, (N + block_size.y - 1) / block_size.y );

    // Launch the HIP kernel
    // The kernel expects row-major (C-style) indexing, which is the default for PyTorch tensors.
    lower_triangular_matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),     // Pointer to the first matrix A
        B.data_ptr<float>(),    // Pointer to the second matrix B
        C.data_ptr<float>(),    // Pointer to the output matrix C
        N                      // Dimension N of the matrices
    );

    return C;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
lower_triangular_matmul = load_inline(
    name="lower_triangular_matmul",
    cpp_sources=lower_triangular_matmul_cpp_source,
    functions=["lower_triangular_matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lower_triangular_matmul = lower_triangular_matmul

    def forward(self, A, B):
        # Call the custom HIP kernel for lower triangular matrix multiplication
        return self.lower_triangular_matmul.lower_triangular_matmul_hip(A, B)