markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, though generally avoid in kernels

// Kernel for matrix multiplication C = A * B
// A: M x K matrix
// B: K x N matrix
// C: M x N matrix
__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Thread index calculation
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Row index for matrix C (and A)
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Column index for matrix C (and B)

    // Check bounds to ensure thread is within the matrix C dimensions
    if (row < M && col < N) {
        float sum = 0.0f;
        // Perform dot product for C[row][col]
        // This loop iterates 'K' times, summing products of corresponding elements
        // from A's row and B's column.
        for (int k = 0; k < K; ++k) {
            // A is M x K, so A[row][k] is at A[row * K + k]
            // B is K x N, so B[k][col] is at B[k * N + col]
            sum += A[row * K + k] * B[k * N + col];
        }
        // Store the computed sum in the output matrix C
        C[row * N + col] = sum;
    }
}

// PyTorch wrapper function to launch the HIP kernel
torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the correct device (HIP/CUDA) and are contiguous
    // Contiguous memory layout simplifies indexing in the kernel
    A = A.contiguous().to(A.device());
    B = B.contiguous().to(B.device());

    // Get dimensions from the input tensors
    int M = A.size(0); // Number of rows in A
    int K = A.size(1); // Number of columns in A (and rows in B)
    int N = B.size(1); // Number of columns in B

    // Basic dimension check: A's columns must match B's rows for matrix multiplication
    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch for multiplication");

    // Create the output tensor C with the same options (dtype, device) as A
    // Using A.options() ensures the output tensor has the same data type and device as A
    auto C = torch::empty({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 16x16 threads (256 threads per block) is a common optimization
    const int TILE_DIM = 16; // Threads per tile dimension (e.g., 16x16)
    dim3 threads(TILE_DIM, TILE_DIM); // 2D thread block (e.g., 16x16 = 256 threads)

    // Calculate grid dimensions to cover all elements of matrix C
    // Each thread block computes a TILE_DIM x TILE_DIM portion of the output matrix C.
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    // Launch the HIP kernel
    hipLaunchKernelGGL(matmul_kernel, blocks, threads, 0, 0, // 0 for shared_mem, 0 for default stream
                       A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);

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

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.matmul.matmul_hip(A, B)