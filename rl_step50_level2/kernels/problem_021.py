import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for element-wise bias addition
elementwise_add_bias_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_bias_kernel(const float* x, const float* bias, float* out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H*W)) % C;
        int c_idx = (idx / (H * W)) % C;
        out[idx] = x[idx] + bias[c_idx];
    }
}

torch::Tensor elementwise_add_bias_hip(torch::Tensor x, torch::Tensor bias) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    bias = bias.contiguous();

    // Get dimensions of the input tensor
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    // Create an output tensor with the same shape and type as the input
    auto out = torch::zeros_like(x);

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    elementwise_add_bias_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        bias.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H, W
    );

    return out;
}
"""

# Define the HIP kernel for element-wise scaling
elementwise_scale_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_scale_kernel(const float* x, const float* scale, float* out, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H*W)) % C;
        int c_idx = (idx / (H * W)) % C;
        out[idx] = x[idx] * scale[c_idx];
    }
}

torch::Tensor elementwise_scale_hip(torch::Tensor x, torch::Tensor scale) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    scale = scale.contiguous();

    // Get dimensions of the input tensor
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    // Create an output tensor with the same shape and type as the input
    auto out = torch::zeros_like(x);

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    elementwise_scale_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        scale.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H, W
    );

    return out;
}
"""

# Load the custom HIP kernels
elementwise_add_bias = load_inline(
    name="elementwise_add_bias",
    cpp_sources=elementwise_add_bias_cpp_source,
    functions=["elementwise_add_bias_hip"],
    verbose=True,
)

elementwise_scale = load_inline(
    name="elementwise_scale",
    cpp_sources=elementwise_scale_cpp_source,
    functions=["elementwise_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused element-wise bias addition,
    scaling, and sigmoid activation using custom HIP kernels, followed by group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        # Initialize the scale parameter and move it to the GPU
        self.scale = nn.Parameter(torch.randn(scale_shape)).cuda()
        # Initialize the group normalization layer and move it to the GPU
        self.group_norm = nn.GroupNorm(num_groups, out_channels).cuda()

        # Store references to the loaded custom HIP operations
        self.elementwise_add_bias_op = elementwise_add_bias
        self.elementwise_scale_op = elementwise_scale

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Perform fused element-wise bias addition using the custom HIP kernel
        x = self.elementwise_add_bias_op.elementwise_add_bias_hip(x, self.bias)

        # Perform fused element-wise scaling using the custom HIP kernel
        x = self.elementwise_scale_op.elementwise_scale_hip(x, self.scale)

        # Apply the sigmoid activation function
        x = torch.sigmoid(x)

        # Perform group normalization
        x = self.group_norm(x)
        
        return x