import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

elu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void elu_kernel(const float* x_ptr, float* out_ptr, float alpha, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x_ptr[idx];
        if (val > 0.0f) {
            out_ptr[idx] = val; // ELU(x) = x if x > 0
        } else {
            out_ptr[idx] = alpha * (expf(val) - 1.0f); // ELU(x) = alpha * (exp(x) - 1) if x <= 0
        }
    }
}

torch::Tensor elu_hip(torch::Tensor x, float alpha) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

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
    """Simple model that performs an ELU activation using a custom HIP kernel."""
    def __init__(self, alpha: float = 1.0):
        """Initializes the ELU model.
        
        Args:
            alpha (float, optional): The alpha parameter for the ELU function. Defaults to 1.0.
        """
        super(ModelNew, self).__init__()
        self.alpha = alpha
        self.elu_op = elu
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies ELU activation to the input tensor using the custom HIP kernel.
        
        Args:
            x (torch.Tensor): Input tensor of any shape.
        
        Returns:
            torch.Tensor: Output tensor with ELU applied, same shape as input.
        """
        return self.elu_op.elu_hip(x, self.alpha)