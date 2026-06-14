import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

leaky_relu_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void leaky_relu_kernel(const float* x, float* out, float negative_slope, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        out[idx] = (val > 0.0f) ? val : val * negative_slope;
    }
}

torch::Tensor leaky_relu_hip(torch::Tensor x, float negative_slope) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    leaky_relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), negative_slope, size);

    return out;
}
"""

leaky_relu = load_inline(
    name="leaky_relu",
    cpp_sources=leaky_relu_cpp_source,
    functions=["leaky_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs a LeakyReLU activation."""
    def __init__(self, negative_slope: float = 0.01):
        """Initializes the LeakyReLU module.
        
        Args:
            negative_slope (float, optional): The negative slope of the activation function. Defaults to 0.01.
        """
        super(ModelNew, self).__init__()
        self.negative_slope = negative_slope
        self.leaky_relu = leaky_relu
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies LeakyReLU activation to the input tensor.
        
        Args:
            x (torch.Tensor): Input tensor of any shape.
        
        Returns:
            torch.Tensor: Output tensor with LeakyReLU applied, same shape as input.
        """
        return self.leaky_relu.leaky_relu_hip(x, self.negative_slope)