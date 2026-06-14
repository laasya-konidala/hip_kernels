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
    // Thread index in the grid
    int row = blockIdx.y * blockDim.y + threadIdx.y; // Row index for matrix C (and A)
    int col = blockIdx.x * blockDim.x + threadIdx.x; // Column index for matrix C (and B)

    // Check bounds to ensure thread is within the matrix C dimensions
    if (row < M && col < N) {
        float sum = 0.0f;
        // Perform dot product for C[row][col]
        // C[row][col] = sum(A[row][k] * B[k][col]) for k from 0 to K-1
        for (int k = 0; k < K; ++k) {
            // Access A[row][k] and B[k][col]
            // Assuming row-major storage for A and B
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0);
    int K = A.size(1); // Must match B.size(0)
    int N = B.size(1); // Output dimension

    // Basic dimension checks (optional but good practice)
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor");
    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch for multiplication");

    // Create the output tensor C with the correct shape and options (dtype, device) as A
    auto C = torch::empty({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 16x16 threads (256 threads per block) is a common optimization
    const int TILE_DIM = 16; // Threads per block in X and Y dimensions
    dim3 block_dim(TILE_DIM, TILE_DIM); // Each block is TILE_DIM x TILE_DIM threads
    dim3 grid_dim(
        (N + TILE_DIM - 1) / TILE_DIM, // Number of blocks in X-direction (for columns)
        (M + TILE_DIM - 1) / TILE_DIM  // Number of blocks in Y-direction (for rows)
    );

    // Launch the HIP kernel
    hipLaunchKernelGGL(matmul_kernel,
                       grid_dim,
                       block_dim,
                       0, // Amount of shared memory to allocate (0 for this simple kernel)
                       0, // Stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N);

    return C;
}
"""

matmul_hip_module = load_inline(
    name="matmul_hip_module",
    cpp_sources=matmul_cpp_source,
    functions=["matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_hip = matmul_hip_module

    def forward(self, A, B):
        return self.matmul_hip.matmul_hip(A, B)