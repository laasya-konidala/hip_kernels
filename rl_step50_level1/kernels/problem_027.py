import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

selu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void selu_kernel(const float* x_ptr, float* out_ptr, int size) {
    const float alpha = 1.6732632423543772848170429916717f;
    const float scale = 1.0507009873554804934193349852946f;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x_val = x_ptr[idx];
        out_ptr[idx] = (x_val > 0) ? (scale * x_val) : (scale * alpha * (expf(x_val) - 1));
    }
}

torch::Tensor selu_hip(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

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
    """
    Optimized model that performs a SELU activation using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.selu_op = selu

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies SELU activation to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of any shape.

        Returns:
            torch.Tensor: Output tensor with SELU applied, same shape as input.
        """
        return self.selu_op.selu_hip(x)