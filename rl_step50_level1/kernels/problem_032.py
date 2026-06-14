import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

hardtanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void hardtanh_kernel(const float* x, float* out, float min_val, float max_val, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        out[idx] = (val < min_val) ? min_val : ((val > max_val) ? max_val : val);
    }
}

torch::Tensor hardtanh_hip(torch::Tensor x, float min_val, float max_val) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hardtanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), min_val, max_val, size);

    return out;
}
"""

hardtanh = load_inline(
    name="hardtanh",
    cpp_sources=hardtanh_cpp_source,
    functions=["hardtanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hardtanh = hardtanh
        self.min_val = -1.0
        self.max_val = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hardtanh.hardtanh_hip(x, self.min_val, self.max_val)