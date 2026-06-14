import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

softsign_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fabsf

__global__ void softsign_kernel(const float* x_ptr, float* out_ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x_val = x_ptr[idx];
        // Softsign(x) = x / (1 + |x|)
        out_ptr[idx] = x_val / (1.0f + fabsf(x_val));
    }
}

torch::Tensor softsign_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    softsign_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

softsign = load_inline(
    name="softsign",
    cpp_sources=softsign_cpp_source,
    functions=["softsign_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.softsign = softsign

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.softsign.softsign_hip(x)