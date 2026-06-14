markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

diagonal_matmul_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void diagonal_matmul_kernel(const float* A_diag, const float* B, float* out, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * M) {
        int row = idx / M;
        out[idx] = A_diag[row] * B[idx];
    }
}

torch::Tensor diagonal_matmul_hip(torch::Tensor A_diag, torch::Tensor B) {
    TORCH_CHECK(A_diag.is_cuda(), "A_diag must be on GPU");
    TORCH_CHECK(B.is_cuda(), "B must be on GPU");
    TORCH_CHECK(A_diag.dtype() == torch::kFloat32, "A_diag must be float32");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32");

    int N = A_diag.size(0);
    int M = B.size(1);
    TORCH_CHECK(B.size(0) == N, "Mismatched dimensions for multiplication: B.rows() != A_diag.length");

    auto out = torch::empty_like(B);

    const int block_size = 256;
    const int num_blocks = (N * M + block_size - 1) / block_size;

    diagonal_matmul_kernel<<<num_blocks, block_size>>>(A_diag.data_ptr<float>(), B.data_ptr<float>(), out.data_ptr<float>(), N, M);

    return out;
}
"""

diagonal_matmul = load_inline(
    name="diagonal_matmul",
    cpp_sources=diagonal_matmul_cpp_source,
    functions=["diagonal_matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Optimized model that performs a matrix multiplication of a diagonal matrix with another matrix using a custom HIP kernel."""
    def __init__(self):
        super(ModelNew, self).__init__()
        self.diagonal_matmul = diagonal_matmul

    def forward(self, A, B):
        """Performs the matrix multiplication using the custom HIP kernel.

        Args:
            A (torch.Tensor): A 1D tensor representing the diagonal of the diagonal matrix. Shape: (N,).
            B (torch.Tensor): A 2D tensor representing the second matrix. Shape: (N, M).

        Returns:
            torch.Tensor: The result of the matrix multiplication. Shape: (N, M).
        """
        return self.diagonal_matmul.diagonal_matmul_hip(A, B)