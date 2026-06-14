import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

hardtanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX and FLT_MIN

__global__ void hardtanh_kernel(const float* x, float* out, int size, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        if (val < min_val) {
            out[idx] = min_val;
        } else if (val > max_val) {
            out[idx] = max_val;
        } else {
            out[idx] = val;
        }
    }
}

torch::Tensor hardtanh_hip(torch::Tensor x, float min_val, float max_val) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hardtanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size, min_val, max_val);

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hardtanh.hardtanh_hip(x, -1.0, 1.0)