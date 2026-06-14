import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_transposed_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, remove if not needed

// Kernel for C = A^T * B^T
// This translates to C[m, n] = sum_k A[k, m] * B[n, k]
// In terms of original matrices: C[m, n] = sum_k A_T[m, k] * B_T[n, k]
__global__ void matmul_transposed_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int m = blockIdx.y * blockDim.y + threadIdx.y;
    int n = blockIdx.x * blockDim.x + threadIdx.x;

    if (m < M && n < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[m * K + k] * B[n * K + k]; // A_T[m, k] * B_T[n, k]
        }
        C[m * N + n] = sum;
    }
}

torch::Tensor matmul_transposed_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // PyTorch's .T creates a view, so we need .contiguous() for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0);

    // Validate dimensions
    if (A.dim() != 2 || B.dim() != 2) {
        AT_ERROR("Inputs must be 2D tensors.");
    }
    if (A.size(1) != B.size(0)) {
        AT_ERROR("Inner dimensions (K) must match for matrix multiplication.");
    }

    // Create the output tensor C with shape (M, N)
    auto C = torch::empty({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    const int TILE_DIM = 16; // A common tile dimension for shared memory optimization
    dim3 threads(TILE_DIM, TILE_DIM); // Each thread block will be TILE_DIM x TILE_DIM
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM); // Calculate grid dimensions

    // Launch the HIP kernel
    hipLaunchKernelGGL(matmul_transposed_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0 // stream (0 for default stream)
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