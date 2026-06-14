import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# --- HIP Kernel for Element-wise Bias Add ---
elementwise_bias_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_bias_add_kernel(const float* input, const float* bias, float* output, int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c_idx = (idx / (D * H * W)) % C;
        int c_idx = (idx / (D * H * W)) % C;
        
        output[idx] = input[idx] + bias[c_idx];
    }
}

torch::Tensor elementwise_bias_add_hip(torch::Tensor input, torch::Tensor bias) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    bias = bias.contiguous();

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an output tensor with the same shape and type as the input
    auto output = torch::zeros_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * D * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    elementwise_bias_add_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        bias.data_ptr<float>(),      // Pointer to bias data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W                // Dimensions passed to the kernel
    );

    return output;
}
"""

# --- HIP Kernel for Element-wise Scaling ---
elementwise_scaling_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_scaling_kernel(const float* input, float* output, int size, float scaling_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * scaling_factor;
    }
}

torch::Tensor elementwise_scaling_hip(torch::Tensor input, float scaling_factor) {
    // Ensure the input tensor is contiguous
    input = input.contiguous();

    // Get the total number of elements
    int size = input.numel();

    // Create an output tensor with the same shape and type as the input
    auto output = torch::zeros_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    elementwise_scaling_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        size,                        // Total number of elements
        scaling_factor               // Scaling factor
    );

    return output;
}
"""

# Load the custom HIP kernels
elementwise_bias_add = load_inline(
    name="elementwise_bias_add",
    cpp_sources=elementwise_bias_add_cpp_source,
    functions=["elementwise_bias_add_hip"],
    verbose=True,
)

elementwise_scaling = load_inline(
    name="elementwise_scaling",
    cpp_sources=elementwise_scaling_cpp_source,
    functions=["elementwise_scaling_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a series of operations:
    1. Transposed 3D convolution
    2. Mean pooling (across depth)
    3. Addition (using custom HIP kernel)
    4. Softmax (across channels)
    5. Tanh activation
    6. Scaling (using custom HIP kernel)
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))  # Broadcastable bias over channels
        self.scaling_factor = scaling_factor
        self.elementwise_bias_add = elementwise_bias_add
        self.elementwise_scaling = elementwise_scaling

    def forward(self, x):
        x = self.conv_transpose(x)                            # (B, C, D, H, W)
        x = x.mean(dim=2, keepdim=True)                       # Mean pool over depth dim (D)
        x = self.elementwise_bias_add.elementwise_bias_add_hip(x, self.bias)  # Bias add per channel
        x = torch.softmax(x, dim=1)                           # Softmax over channels
        x = torch.tanh(x)                                     # Nonlinearity
        x = self.elementwise_scaling.elementwise_scaling_hip(x, self.scaling_factor)  # Scaling
        return x