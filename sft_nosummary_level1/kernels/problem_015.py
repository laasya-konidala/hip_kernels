markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_lower_triangular_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf debugging, remove in production

__global__ void matmul_lower_triangular_kernel(const float* A, const float* B, float* C, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < N && col < N) {
        float sum = 0.0f;
        // Since A is lower triangular, A[row][k] will be 0 if k > row.
        // Since B is lower triangular, B[k][col] will be 0 if k < col.
        // Therefore, the non-zero contributions for C[row][col] come from k <= row and k >= col.
        // This means k ranges from col to row.
        for (int k = col; k <= row; ++k) { // Optimized loop bounds based on triangle properties
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_lower_triangular_hip(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda(), "A must be a CUDA tensor");
    TORCH_CHECK(B.is_cuda(), "B must be a CUDA tensor");
    TORCH_CHECK(A.is_floating_point(), "A must be a floating-point tensor");
    TORCH_CHECK(B.is_floating_point(), "B must be a floating-point tensor");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32");
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor");
    TORCH_CHECK(A.size(0) == A.size(1), "A must be square");
    TORCH_CHECK(B.size(0) == B.size(1), "B must be square");
    TORCH_CHECK(A.size(0) == B.size(0), "Matrices A and B must have the same dimension");

    int N = A.size(0);
    auto C = torch::empty_like(A);

    const int TILE_DIM = 32; // Common tile dimension for shared memory optimization
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (N + TILE_DIM - 1) / TILE_DIM);

    matmul_lower_triangular_kernel<<<blocks, threads>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);

    return C;
}
"""

matmul_lower_triangular = load_inline(
    name="matmul_lower_triangular",
    cpp_sources=matmul_lower_triangular_cpp_source,
    functions=["matmul_lower_triangular_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_lower_triangular = matmul_lower_triangular

    def forward(self, A, B):
        return self.matmul_lower_triangular.matmul_lower_triangular_hip(A, B)