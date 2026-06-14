import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for element-wise addition
elementwise_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// PyTorch wrapper for element-wise addition
torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise addition HIP kernel
elementwise_add = load_inline(
    name="elementwise_add",
    cpp_sources=elementwise_add_cpp_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, applies Group Normalization, Tanh, HardSwish, 
    Residual Addition (using custom HIP kernel), and LogSumExp.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the group normalization layer and move it to the GPU
        self.group_norm = nn.GroupNorm(groups, out_channels, eps=eps).cuda()
        # Initialize the Tanh activation function
        self.tanh = nn.Tanh()
        # Initialize the Hardswish activation function
        self.hard_swish = nn.Hardswish()
        # Store the custom element-wise addition HIP kernel
        self.elementwise_add = elementwise_add

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Convolution
        x_conv = self.conv(x)
        # Group Normalization
        x_norm = self.group_norm(x_conv)
        # Tanh
        x_tanh = self.tanh(x_norm)
        # HardSwish
        x_hard_swish = self.hard_swish(x_tanh)
        # Residual Addition (using custom HIP kernel)
        x_res = self.elementwise_add.elementwise_add_hip(x_conv, x_hard_swish)
        # LogSumExp
        x_logsumexp = torch.logsumexp(x_res, dim=1, keepdim=True)
        return x_logsumexp

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 128, 128
kernel_size = 3
groups = 16

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, groups]