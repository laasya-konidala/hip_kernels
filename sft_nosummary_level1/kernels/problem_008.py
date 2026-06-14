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
    // Calculate global row and column index for the output matrix C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we are within the output matrix dimensions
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

// Wrapper function to be called from PyTorch
torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the correct device (HIP/CUDA)
    // and have the expected data type (float).
    // FIX: Changed A.is_cuda() to A.is_hip() and B.is_cuda() to B.is_hip()
    // as per the instructions to use AMD HIP kernels.
    TORCH_CHECK(A.is_hip(), "A must be a HIP tensor.");
    TORCH_CHECK(B.is_hip(), "B must be a HIP tensor.");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be of float32 type.");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be of float32 type.");

    // Get dimensions from the input tensors
    int M = A.size(0); // Rows of A
    int K = A.size(1); // Columns of A, also rows of B
    int N = B.size(1); // Columns of B

    // Basic dimension check for matrix multiplication validity
    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch for multiplication.");

    // Create the output tensor C with the correct shape and options (dtype, device) as A
    auto C = torch::empty({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 16x16 threads (256 threads per block) is a common optimization
    const int TILE_DIM = 16; // Threads per block in X and Y dimensions
    dim3 block_dim(TILE_DIM, TILE_DIM);
    // Calculate grid dimensions to cover all elements of the output matrix C
    dim3 grid_dim(
        (N + TILE_DIM - 1) / TILE_DIM, // Grid X for columns
        (M + TILE_DIM - 1) / TILE_DIM  // Grid Y for rows
    );

    // Launch the HIP kernel
    hipLaunchKernelGGL(matmul_kernel,
                       grid_dim,
                       block_dim,
                       0, // Amount of shared memory to allocate (0 for this kernel)
                       0, // Stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N);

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