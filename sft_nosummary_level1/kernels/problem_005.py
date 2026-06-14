markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matrix_scalar_mul_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void matrix_scalar_mul_kernel(const float* A, float s, float* C, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        C[idx] = A[idx] * s;
    }
}

torch::Tensor matrix_scalar_mul_hip(torch::Tensor A, float s) {
    auto size = A.numel();
    auto C = torch::empty_like(A);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    matrix_scalar_mul_kernel<<<num_blocks, block_size>>>(A.data_ptr<float>(), s, C.data_ptr<float>(), size);

    return C;
}
"""

matrix_scalar_mul = load_inline(
    name="matrix_scalar_mul",
    cpp_sources=matrix_scalar_mul_cpp_source,
    functions=["matrix_scalar_mul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matrix_scalar_mul = matrix_scalar_mul

    def forward(self, A, s):
        return self.matrix_scalar_mul.matrix_scalar_mul_hip(A, s)