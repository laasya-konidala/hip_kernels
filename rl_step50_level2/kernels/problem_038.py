import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# HIP kernel for element-wise clamping
clamp_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void clamp_kernel(const float* input, float* output, float min_val, float max_val, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(min_val, fminf(input[idx], max_val));
    }
}

torch::Tensor clamp_hip(torch::Tensor input, float min_val, float max_val) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    clamp_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), min_val, max_val, size);

    return output;
}
"""

# HIP kernel for element-wise multiplication by a channel-wise scale
multiply_scale_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void multiply_scale_kernel(const float* input, const float* scale, float* output, int size, int channels, int channel_stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int c_idx = idx / channel_stride;
        output[idx] = input[idx] * scale[c_idx];
    }
}

torch::Tensor multiply_scale_hip(torch::Tensor input, torch::Tensor scale) {
    auto size = input.numel();
    auto output = torch::empty_like(input);
    auto channels = input.size(1);
    auto channel_stride = input.size(2) * input.size(3) * input.size(4);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    multiply_scale_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), scale.data_ptr<float>(), output.data_ptr<float>(), size, channels, channel_stride);

    return output;
}
"""

# Load the custom HIP kernels
clamp = load_inline(
    name="clamp",
    cpp_sources=clamp_cpp_source,
    functions=["clamp_hip"],
    verbose=True,
)

multiply_scale = load_inline(
    name="multiply_scale",
    cpp_sources=multiply_scale_cpp_source,
    functions=["multiply_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs average pooling, 3D transposed convolution, clamping,
    spatial softmax, and multiplication by a learnable scale using custom HIP kernels.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))
        self.clamp_hip = clamp
        self.multiply_scale_hip = multiply_scale

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, depth, height, width).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_channels, depth, height, width).
        """
        x = self.avg_pool(x)
        x = self.conv_transpose(x)
        x = self.clamp_hip.clamp_hip(x, self.clamp_min, self.clamp_max)
        b, c, d, h, w = x.shape
        x = x.view(b, c, -1)                     # flatten spatial dims
        x = torch.softmax(x, dim=2)
        x = x.view(b, c, d, h, w)
        x = self.multiply_scale_hip.multiply_scale_hip(x, self.scale)
        return x