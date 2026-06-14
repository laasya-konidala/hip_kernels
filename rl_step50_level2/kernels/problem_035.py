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

__global__ void elementwise_subtract_kernel(const float* input, float* output, float subtract_value, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] - subtract_value;
    }
}

torch::Tensor elementwise_subtract_hip(torch::Tensor input, float subtract_value) {
    auto size = input.numel();
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_subtract_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), subtract_value, size);

    return output;
}
"""

# Define the HIP kernel for element-wise Hardswish activation
hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

__global__ void hardswish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        output[idx] = val * fmaxf(0.0f, fminf(1.0f, (val + 3.0f) / 6.0f);
    }
}

torch::Tensor hardswish_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hardswish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);

    return output;
}
"""

# Define the HIP kernel for element-wise Mish activation
mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf

__global__ void mish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        float e_x = expf(val);
        float tanh_ln_e_x_plus_1 = tanhf(logf(e_x + 1.0f));
        output[idx] = val * tanh_ln_e_x_plus_1;
    }
}

torch::Tensor mish_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    mish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);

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

hardswish = load_inline(
    name="hardswish",
    cpp_sources=hardswish_cpp_source,
    functions=["hardswish_hip"],
    verbose=True,
)

mish = load_inline(
    name="mish",
    cpp_sources=mish_cpp_source,
    functions=["mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, subtracts a value, applies Hardswish, MaxPool, and Mish activation functions
    using custom HIP kernels for subtraction, Hardswish, and Mish.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)
        
        # Store references to the loaded custom HIP kernels
        self.elementwise_subtract = elementwise_subtract
        self.hardswish = hardswish
        self.mish = mish

    def forward(self, x):
        x = self.conv(x)
        
        # Use the custom HIP kernel for subtraction
        x = self.elementwise_subtract.elementwise_subtract_hip(x, self.subtract_value)
        
        # Use the custom HIP kernel for Hardswish activation
        x = self.hardswish.hardswish_hip(x)
        
        x = self.pool(x)
        
        # Use the custom HIP kernel for Mish activation
        x = self.mish.mish_hip(x)
        
        return x