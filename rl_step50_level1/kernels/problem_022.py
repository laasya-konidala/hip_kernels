import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

tanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void tanh_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = tanhf(x[idx]); // Use tanhf for float
    }
}

torch::Tensor tanh_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    tanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

tanh_hip_extension = load_inline(
    name="tanh_hip_extension",
    cpp_sources=tanh_cpp_source,
    functions=["tanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Tanh activation using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.tanh_hip_func = tanh_hip_extension.tanh_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Tanh activation to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Tanh applied, same shape as input.
        """
        return self.tanh_hip_func(x)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []