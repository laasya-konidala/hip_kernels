import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for Swish activation (x * sigmoid(x))
swish_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf

__global__ void swish_kernel(const float* x_ptr, float* out_ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x_val = x_ptr[idx];
        // sigmoid(x) = 1 / (1 + exp(-x))
        float sigmoid_x = 1.0f / (1.0f + expf(-x_val));
        out_ptr[idx] = x_val * sigmoid_x; // Swish activation
    }
}

// PyTorch wrapper for the Swish HIP kernel
torch::Tensor fused_swish_hip(torch::Tensor x) {
    // Ensure the input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    swish_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        size
    );

    return out;
}
"""

# Define the HIP kernel for HardSwish activation (x * min(max(x + 3, 0), 6) / 6)
hardswish_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

__global__ void hardswish_kernel(const float* x_ptr, float* out_ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x_val = x_ptr[idx];
        // HardSwish(x) = x * torch.clamp(x + 3, 0, 6) / 6
        float y_plus_3 = x_val + 3.0f;
        // Equivalent to torch.clamp(y_plus_3, 0, 6)
        float relu6_val = fmaxf(0.0f, fminf(6.0f, y_plus_3));
        out_ptr[idx] = x_val * relu6_val / 6.0f;
    }
}

// PyTorch wrapper for the HardSwish HIP kernel
torch::Tensor fused_hardswish_hip(torch::Tensor x) {
    // Ensure the input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    hardswish_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        size
    );

    return out;
}
"""

# Load the custom HIP kernels
fused_swish = load_inline(
    name="fused_swish",
    cpp_sources=swish_kernel_source,
    functions=["fused_swish_hip"],
    verbose=True,
)

fused_hardswish = load_inline(
    name="fused_hardswish",
    cpp_sources=hardswish_kernel_source,
    functions=["fused_hardswish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, applies a custom HIP Swish activation,
    group normalization, and then a custom HIP HardSwish activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the CUDA device
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias).cuda()
        # Initialize the group normalization layer and move it to the CUDA device
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels, eps=eps).cuda()
        
        # Store references to the fused HIP operations
        self.swish_op = fused_swish
        self.hardswish_op = fused_hardswish

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Apply the custom HIP Swish activation
        x = self.swish_op.fused_swish_hip(x)
        
        # Apply group normalization
        x = self.group_norm(x)
        
        # Apply the custom HIP HardSwish activation
        x = self.hardswish_op.fused_hardswish_hip(x)
        
        return x