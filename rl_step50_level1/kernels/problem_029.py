import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

softplus_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void softplus_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = logf(1.0f + expf(x[idx]));
    }
}

torch::Tensor softplus_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    softplus_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

softplus = load_inline(
    name="softplus",
    cpp_sources=softplus_cpp_source,
    functions=["softplus_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs a Softplus activation using a custom HIP kernel."""
    def __init__(self):
        super(ModelNew, self).__init__()
        self.softplus = softplus

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies Softplus activation to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with Softplus applied, same shape as input.
        """
        return self.softplus.softplus_hip(x)