import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# HIP kernel for element-wise multiplication by a scalar
elementwise_mul_scalar_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_mul_scalar_kernel(const float* input, float* output, int size, float scalar) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * scalar;
    }
}

torch::Tensor elementwise_mul_scalar_hip(torch::Tensor input, float scalar) {
    auto size = input.numel();
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_mul_scalar_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, scalar);

    return output;
}
"""

# HIP kernel for element-wise clamp
elementwise_clamp_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_clamp_kernel(const float* input, float* output, int size, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        output[idx] = (val < min_val) ? min_val : ((val > max_val) ? max_val : val);
    }
}

torch::Tensor elementwise_clamp_hip(torch::Tensor input, float min_val, float max_val) {
    auto size = input.numel();
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_clamp_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size, min_val, max_val);

    return output;
}
"""

elementwise_mul_scalar = load_inline(
    name="elementwise_mul_scalar",
    cpp_sources=elementwise_mul_scalar_cpp_source,
    functions=["elementwise_mul_scalar_hip"],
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
    Optimized model that performs a transposed 3D convolution, multiplies by a scalar, applies max pooling, 
    global average pooling, and clamps the output using custom HIP kernels.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1
        self.elementwise_mul_scalar = elementwise_mul_scalar
        self.elementwise_clamp = elementwise_clamp

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.elementwise_mul_scalar.elementwise_mul_scalar_hip(x, self.scale)
        x = self.maxpool(x)
        x = self.global_avg_pool(x)
        x = self.elementwise_clamp.elementwise_clamp_hip(x, self.clamp_min, self.clamp_max)
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
scale = 0.5
maxpool_kernel_size = 2

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size]