import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# HIP kernel for element-wise scaling
elementwise_scale_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_scale_kernel(const float* x, const float* scale, float* out, int size, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int c_idx = idx / (size / C); // Calculate channel index
        out[idx] = x[idx] * scale[c_idx];
    }
}

torch::Tensor elementwise_scale_hip(torch::Tensor x, torch::Tensor scale) {
    auto size = x.numel();
    auto C = x.size(1); // Number of channels
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_scale_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        scale.data_ptr<float>(),
        out.data_ptr<float>(),
        size,
        C
    );

    return out;
}
"""

# HIP kernel for element-wise clamping
elementwise_clamp_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_clamp_kernel(const float* x, float* out, int size, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(min_val, fminf(x[idx], max_val));
    }
}

torch::Tensor elementwise_clamp_hip(torch::Tensor x, float min_val, float max_val) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_clamp_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        size,
        min_val,
        max_val
    );

    return out;
}
"""

elementwise_scale = load_inline(
    name="elementwise_scale",
    cpp_sources=elementwise_scale_cpp_source,
    functions=["elementwise_scale_hip"],
    verbose=True,
)

elementwise_clamp = load_inline(
    name="elementwise_clamp",
    cpp_sources=elementwise_clamp_cpp_source,
    functions=["elementwise_clamp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs convolution, group normalization, scaling, max pooling, and clamping
    using custom HIP kernels for scaling and clamping.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.group_norm = nn.GroupNorm(num_groups, out_channels).cuda()
        self.scale = nn.Parameter(torch.ones(scale_shape)).cuda()
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size).cuda()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.elementwise_scale = elementwise_scale
        self.elementwise_clamp = elementwise_clamp

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, in_channels, height, width).
        Returns:
            Output tensor of shape (batch_size, out_channels, height\', width\').
        """
        x = self.conv(x)
        x = self.group_norm(x)
        x = self.elementwise_scale.elementwise_scale_hip(x, self.scale)
        x = self.maxpool(x)
        x = self.elementwise_clamp.elementwise_clamp_hip(x, self.clamp_min, self.clamp_max)
        return x

batch_size = 128
in_channels = 8
out_channels = 64
height, width = 128, 128 
kernel_size = 3
num_groups = 16
scale_shape = (out_channels, 1, 1)
maxpool_kernel_size = 4
clamp_min = 0.0
clamp_max = 1.0

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width).cuda()]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max]