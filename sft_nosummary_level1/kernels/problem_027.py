import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

selu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

__global__ void selu_kernel(const float* x, float* out, int size) {
    const float lambda = 1.0507009873554804934193349852946;
    const float alpha = 1.6732632423543772848170429916718;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        out[idx] = lambda * (val > 0 ? val : alpha * (expf(val) - 1));
    }
}

torch::Tensor selu_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    selu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

selu = load_inline(
    name="selu",
    cpp_sources=selu_cpp_source,
    functions=["selu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.selu_op = selu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.selu_op.selu_hip(x)