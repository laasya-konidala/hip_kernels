import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

swish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void swish_kernel(const float* x_ptr, float* out_ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x_val = x_ptr[idx];
        // Swish(x) = x * sigmoid(x) = x * (1 / (1 + exp(-x)))
        float sigmoid_val = 1.0f / (1.0f + expf(-x_val));
        out_ptr[idx] = x_val * sigmoid_val;
    }
}

torch::Tensor swish_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    swish_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

swish = load_inline(
    name="swish",
    cpp_sources=swish_cpp_source,
    functions=["swish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.swish = swish

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.swish.swish_hip(x)