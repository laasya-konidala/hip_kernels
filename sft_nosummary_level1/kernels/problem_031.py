import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

elu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf

__global__ void elu_kernel(const float* x, float* out, float alpha, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = (x[idx] > 0.0f) ? x[idx] : alpha * (expf(x[idx]) - 1.0f);
    }
}

torch::Tensor elu_hip(torch::Tensor x, float alpha) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), alpha, size);

    return out;
}
"""

elu = load_inline(
    name="elu",
    cpp_sources=elu_cpp_source,
    functions=["elu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, alpha: float = 1.0) -> None:
        super(ModelNew, self).__init__()
        self.alpha = alpha
        self.elu_op = elu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.elu_op.elu_hip(x, self.alpha)