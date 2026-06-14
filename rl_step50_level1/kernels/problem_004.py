import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matrix_vector_mul_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void matrix_vector_mul_kernel(const float* A, const float* B, float* C, int M, int K) {
    int m_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (m_idx < M) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[m_idx * K + k_idx] * B[k_idx];
        }
        C[m_idx] = sum;
    }
}

torch::Tensor matrix_vector_mul_hip(torch::Tensor A, torch::Tensor B) {
    int M = A.size(0);
    int K = A.size(1);

    // Ensure dimensions match for matrix-vector multiplication
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor (M, K)");
    TORCH_CHECK(B.dim() == 2 && B.size(1) == 1, "B must be a 2D tensor (K, 1)");
    TORCH_CHECK(A.size(1) == B.size(0), "Dimension mismatch: A.K != B.K");

    auto C = torch::zeros({M, 1}, A.options());

    const int block_size = 256;
    const int num_blocks = (M + block_size - 1) / block_size;

    matrix_vector_mul_kernel<<<num_blocks, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        K
    );

    return C;
}
"""

matrix_vector_mul = load_inline(
    name="matrix_vector_mul",
    cpp_sources=matrix_vector_mul_cpp_source,
    functions=["matrix_vector_mul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matrix_vector_mul = matrix_vector_mul

    def forward(self, A, B):
        return self.matrix_vector_mul.matrix_vector_mul_hip(A, B)