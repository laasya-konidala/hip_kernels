import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

tall_skinny_matmul_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

// Kernel for tall and skinny matrix multiplication (C = A * B)
// A: M x K
// B: K x N
// C: M x N
__global__ void tall_skinny_matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Calculate global row and column index for the output matrix C
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we are within the dimensions of C
    if (row < M && col < N) {
        float sum = 0.0f;
        // Perform the dot product for C[row][col]
        // C[row][col] = sum_k (A[row][k] * B[k][col])
        // A is M x K, B is K x N
        // A is accessed as A[row * K + k]
        // B is accessed as B[k * N + col]
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor tall_skinny_matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0); // rows of A
    int K = A.size(1); // columns of A, rows of B
    int N = B.size(1); // columns of B

    // Create the output tensor C with shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 16x16 threads (256 threads per block) is a common optimization
    dim3 block_size(16, 16); 
    // Calculate grid dimensions to cover all elements of C
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, // Number of blocks in X-direction (for columns)
                    (M + block_size.y - 1) / block_size.y ); // Number of blocks in Y-direction (for rows)

    // Launch the HIP kernel
    // The arguments are: kernel function, grid dimensions, block dimensions, shared memory bytes (0 for this kernel),
    // stream (0 for default stream), and kernel arguments.
    tall_skinny_matmul_kernel<<<grid_size, block_size, 0, 0>>>(
        A.data_ptr<float>(), // Pointer to data of A
        B.data_ptr<float>(), // Pointer to data of B
        C.data_ptr<float>(), // Pointer to data of C
        M, K, N               // Dimensions passed to the kernel
    );

    return C;
}
"""

# Load the HIP kernel and its Python wrapper function
tall_skinny_matmul = load_inline(
    name="tall_skinny_matmul",
    cpp_sources=tall_skinny_matmul_cpp_source,
    functions=["tall_skinny_matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tall_skinny_matmul = tall_skinny_matmul

    def forward(self, A, B):
        return self.tall_skinny_matmul.tall_skinny_matmul_hip(A, B)