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

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N) {
    // Calculate global row and column index for the output matrix C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we are within the matrix dimensions
    if (row < N && col < N) {
        float sum = 0.0f;
        // Perform the dot product for the current element C[row][col]
        // This computes the sum of A[row][k] * B[k][col] for k from 0 to N-1
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous().cuda();
    B = B.contiguous().cuda();

    // Get the dimension N from the input tensors (assuming square matrices of size N x N)
    int N = A.size(0);

    // Create the output tensor C on the CUDA device, initialized to zeros, with the same options (dtype, device) as A
    auto C = torch::zeros_like(A);

    // Define block and grid dimensions for a 2D kernel launch
    // Using a 16x16 thread block is a common choice for matrix multiplication
    // It provides a good balance between occupancy and shared memory usage
    dim3 block_size(16, 16); 
    // Calculate grid dimensions to cover the entire N x N matrix
    dim3 grid_size((N + block_size.x - 1) / block_size.x, (N + block_size.y - 1) / block_size.y);

    // Launch the HIP kernel
    // The kernel expects raw pointers to float data, so we use data_ptr<float>()
    matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        N
    );

    return C;
}
"""

matmul = load_inline(
    name="matmul",
    cpp_sources=matmul_cpp_source,
    functions=["matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul = matmul

    def forward(self, A, B):
        return self.matmul.matmul_hip(A, B)