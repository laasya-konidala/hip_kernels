import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_scale_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose_scale_kernel(const float* input, float* output, float scale_factor, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * scale_factor;
    }
}

torch::Tensor conv_transpose_scale_hip(torch::Tensor input, float scale_factor) {
    auto size = input.numel();
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    conv_transpose_scale_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scale_factor, size);

    return output;
}
"""

conv_transpose_scale = load_inline(
    name="conv_transpose_scale",
    cpp_sources=conv_transpose_scale_kernel_source,
    functions=["conv_transpose_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, scales the output, applies batch normalization,
    and then performs global average pooling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size)
        self.scale_factor = scale_factor
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.conv_transpose_scale = conv_transpose_scale

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.conv_transpose_scale.conv_transpose_scale_hip(x, self.scale_factor)
        x = self.batch_norm(x)
        x = self.global_avg_pool(x)
        return x

batch_size = 16
in_channels = 64
out_channels = 128
depth, height, width = 16, 32, 32
kernel_size = 5
scale_factor = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scale_factor]