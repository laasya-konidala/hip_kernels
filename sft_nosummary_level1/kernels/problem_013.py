markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_symmetric_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, though generally avoid in kernels

__global__ void matmul_symmetric_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; ++k) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_symmetric_hip(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "A must be a CUDA tensor.");
    TORCH_CHECK(B.is_cuda(), "B must be a CUDA tensor.");
    TORCH_CHECK(A.is_floating_point(), "A must be a floating-point tensor.");
    TORCH_CHECK(B.is_floating_point(), "B must be a floating-point tensor.");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32.");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32.");
    TORCH_CHECK(A.dim() == 2 && A.size(0) == A.size(1), "A must be a square matrix.");
    TORCH_CHECK(B.dim() == 2 && B.size(0) == B.size(1), "B must be a square matrix.");
    TORCH_CHECK(A.size(0) == B.size(0), "Matrices A and B must have the same dimension.");

    int N = A.size(0);
    auto C = torch::empty_like(A);

    const int TILE_DIM = 16; // A common tile dimension for shared memory optimization
    const int BLOCK_ROWS = TILE_DIM;
    const int BLOCK_COLS = TILE_DIM;

    dim3 threads(BLOCK_COLS, BLOCK_ROWS);
    dim3 blocks((N + BLOCK_COLS - 1) / BLOCK_COLS, (N + BLOCK_ROWS - 1) / BLOCK_ROWS);

    matmul_symmetric_kernel<<<blocks, threads>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);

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