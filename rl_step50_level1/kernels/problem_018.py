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
    // A: (K, M) - transposed from (M, K)
    // B: (K, N) - transposed from (N, K)
    // C: (M, N)

    // Calculate global row and column index for the output matrix C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we are within the output matrix dimensions
    if (row < M && col < N) {
        float sum = 0.0f;
        // Perform the dot product for C[row][col]
        // This computes the sum of A[row][k] * B[k][col] for k from 0 to K-1
        // Since A is (K, M), A[row][k] is A[k * M + row]
        // Since B is (K, N), B[k][col] is B[k * N + col]
        for (int k = 0; k < K; ++k) {
            sum += A[k * M + row] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_transposed_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the HIP device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous().to(A.device());
    B = B.contiguous().to(B.device());

    // Get dimensions from the input tensors
    int M = A.size(1); // Original M, now rows of A.T
    int K = A.size(0); // Original K, now columns of A.T and rows of B.T
    int N = B.size(1); // Original N, now columns of B.T

    // Create the output tensor C with shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover all elements of the output matrix C
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, // Number of blocks in X-direction for N columns
                    (M + block_size.y - 1) / block_size.y ); // Number of blocks in Y-direction for M rows

    // Launch the HIP kernel
    // The kernel expects pointers to the data, and the dimensions M, K, N.
    matmul_transposed_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(), // Pointer to data of A (K, M)
        B.data_ptr<float>(), // Pointer to data of B (K, N)
        C.data_ptr<float>(), // Pointer to data of C (M, N)
        M, K, N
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

M = 1024 * 2
K = 4096 * 2
N = 2048 * 2

def get_inputs():
    A = torch.rand(K, M)
    B = torch.rand(N, K)
    return [A, B]

def get_init_inputs():
    return []