import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_multiply_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void conv_transpose_multiply_kernel(const float* input, float* output, float multiplier, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (W * H * C);

        int input_idx = n * C * H * W + c * H * W + h * W + w;
        output[idx] = input[input_idx] * multiplier;
    }
}

torch::Tensor conv_transpose_multiply_hip(torch::Tensor input, float multiplier) {
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (N * C * H * W + block_size - 1) / block_size;

    conv_transpose_multiply_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        multiplier,
        N, C, H, W
    );

    return output;
}
"""

conv_transpose_multiply = load_inline(
    name="conv_transpose_multiply",
    cpp_sources=conv_transpose_multiply_cpp_source,
    functions=["conv_transpose_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, multiplies by a scalar, applies global average pooling,
    and another global average pooling using custom HIP kernels.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier
        self.conv_transpose_multiply = conv_transpose_multiply

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.conv_transpose_multiply.conv_transpose_multiply_hip(x, self.multiplier)
        x = torch.mean(x, dim=[2, 3], keepdim=True)  # First global average pooling
        x = torch.mean(x, dim=[2, 3], keepdim=True)  # Second global average pooling
        return x