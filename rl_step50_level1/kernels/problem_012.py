import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_diagonal_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void matmul_diagonal_kernel(const float* A, const float* B, float* C, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * M) {
        int row = idx / M;
        C[idx] = A[row] * B[idx];
    }
}

torch::Tensor matmul_diagonal_hip(torch::Tensor A, torch::Tensor B) {
    int N = A.size(0);
    int M = B.size(1);
    auto C = torch::zeros_like(B);

    const int block_size = 256;
    const int num_blocks = (N * M + block_size - 1) / block_size;

    matmul_diagonal_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N, M);

    return C;
}
"""

matmul_diagonal = load_inline(
    name="matmul_diagonal",
    cpp_sources=matmul_diagonal_cpp_source,
    functions=["matmul_diagonal_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs a matrix multiplication of a diagonal matrix with another matrix.
    C = diag(A) * B
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.matmul_diagonal = matmul_diagonal

    def forward(self, A, B):
        """Performs the matrix multiplication.
        Args:
            A (torch.Tensor): A 1D tensor representing the diagonal of the diagonal matrix. Shape: (N,).
            B (torch.Tensor): A 2D tensor representing the second matrix. Shape: (N, M).
        Returns:
            torch.Tensor: The result of the matrix multiplication. Shape: (N, M).
        """
        # Logically equivalent to torch.diag(A) @ B 
        # more efficient as no need to materialize a full N×N matrix
        return self.matmul_diagonal.matmul_diagonal_hip(A, B)

M = 4096
N = 4096

def get_inputs():
    A = torch.rand(N)
    B = torch.rand(N, M)
    return [A, B]

def get_init_inputs():
    return []  # No special initialization inputs needed