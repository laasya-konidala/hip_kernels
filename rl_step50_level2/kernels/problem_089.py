import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for element-wise subtraction
elementwise_subtract_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_subtract_kernel(const float* input, const float* subtract, float* output, int size, int num_channels) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int channel_idx = idx / (size / num_channels);
        output[idx] = input[idx] - subtract[channel_idx];
    }
}

torch::Tensor elementwise_subtract_hip(torch::Tensor input, torch::Tensor subtract) {
    auto size = input.numel();
    auto num_channels = input.size(1);
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_subtract_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        subtract.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        num_channels
    );

    return output;
}
"""

# Define the HIP kernel for element-wise Swish activation (x * sigmoid(x))
elementwise_swish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void elementwise_swish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = input[idx];
        // Swish activation: x * sigmoid(x) = x * (1 / (1 + exp(-x)))
        output[idx] = x * (1.0f / (1.0f + expf(-x));
    }
}

torch::Tensor elementwise_swish_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_swish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size
    );

    return output;
}
"""

# Define the HIP kernel for max pooling across channels (dim=1)
channel_max_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For -FLT_MAX

__global__ void channel_max_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = N * D * H * W;
    if (idx < total_output_elements) {
        int n = idx / (D * H * W);
        int d = (idx / (H * W)) % D;
        int h = (idx / W) % H;
        int w = idx % W;

        float max_val = -FLT_MAX; // Initialize with a very small float value
        for (int c = 0; c < C; ++c) {
            int input_linear_idx = n * C * D * H * W + c * D * H * W + d * H * W + h * W + w;
            if (input[input_linear_idx] > max_val) {
                max_val = input[input_linear_idx];
            }
        }
        output[idx] = max_val;
    }
}

torch::Tensor channel_max_hip(torch::Tensor input) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto D = input.size(2);
    auto H = input.size(3);
    auto W = input.size(4);

    auto output = torch::zeros({N, D, H, W}, input.options());

    const int block_size = 256;
    const int total_output_elements = N * D * H * W;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    channel_max_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

# Load the custom HIP kernels
elementwise_subtract = load_inline(
    name="elementwise_subtract",
    cpp_sources=elementwise_subtract_cpp_source,
    functions=["elementwise_subtract_hip"],
    verbose=True,
)

elementwise_swish = load_inline(
    name="elementwise_swish",
    cpp_sources=elementwise_swish_cpp_source,
    functions=["elementwise_swish_hip"],
    verbose=True,
)

channel_max = load_inline(
    name="channel_max",
    cpp_sources=channel_max_cpp_source,
    functions=["channel_max_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a sequence of operations:
        - ConvTranspose3d
        - MaxPool3d
        - Softmax
        - Subtract (using custom HIP kernel)
        - Swish (using custom HIP kernel)
        - Max (using custom HIP kernel)
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.max_pool = nn.MaxPool3d(kernel_size=pool_kernel_size, stride=pool_stride, padding=pool_padding)
        self.subtract = nn.Parameter(torch.randn(out_channels)) # Assuming subtraction is element-wise across channels
        self.elementwise_subtract = elementwise_subtract
        self.elementwise_swish = elementwise_swish
        self.channel_max = channel_max

    def forward(self, x):
        x = self.conv_transpose(x)
        x = self.max_pool(x)
        x = torch.softmax(x, dim=1) # Apply softmax across channels (dim=1)
        x = self.elementwise_subtract.elementwise_subtract_hip(x, self.subtract.view(1, -1, 1, 1, 1)) # Subtract across channels
        x = self.elementwise_swish.elementwise_swish_hip(x) # Swish activation
        x = self.channel_max.channel_max_hip(x) # Max pooling across channels
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
pool_kernel_size = 2
pool_stride = 2
pool_padding = 0

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, pool_stride, pool_padding]