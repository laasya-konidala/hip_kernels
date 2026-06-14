import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_divide_leakyrelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Fused kernel for element-wise division by a constant,
// followed by LeakyReLU activation.
// This kernel takes an input tensor, divides each element by a constant,
// and then applies the LeakyReLU activation function.
// LeakyReLU(x) = max(0, x) + negative_slope * min(0, x)
// For negative_slope=0.01, it's x if x > 0, else 0.01 * x.
__global__ void fused_divide_leakyrelu_kernel(const float* input, float* output, int size, float divisor, float negative_slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // 1. Element-wise division
        float val = input[idx] / divisor;

        // 2. LeakyReLU activation
        // LeakyReLU(x) = max(0, x) + negative_slope * min(0, x)
        // For negative_slope=0.01, it's x if x > 0, else 0.01 * x.
        if (val > 0) {
            output[idx] = val;
        } else {
            output[idx] = negative_slope * val; // val is already negative here
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_divide_leakyrelu_hip(torch::Tensor input, float divisor, float negative_slope) {
    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Create an output tensor with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // Get the total number of elements
    auto size = input.numel();

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_divide_leakyrelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Input data pointer
        output.data_ptr<float>(),    // Output data pointer
        size,                        // Total number of elements
        divisor,                     // Constant to divide by
        negative_slope               // Negative slope for LeakyReLU
    );

    return output;
}
"""

# Load the HIP kernel and its Python wrapper
fused_divide_leakyrelu = load_inline(
    name="fused_divide_leakyrelu",
    cpp_sources=conv_divide_leakyrelu_cpp_source,
    functions=["fused_divide_leakyrelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Optimized model that performs a convolution, then a fused division by a constant
    and LeakyReLU activation using a custom HIP kernel for improved performance on AMD GPUs."""
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the CUDA device
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store the division constant
        self.divisor = divisor
        
        # Store the negative slope for LeakyReLU (default is 0.01 in PyTorch's F.leaky_relu)
        self.leakyrelu_negative_slope = 0.01 
        
        # Store the loaded fused HIP operation
        self.fused_divide_leakyrelu_op = fused_divide_leakyrelu

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for division and LeakyReLU activation
        x = self.fused_divide_leakyrelu_op.fused_divide_leakyrelu_hip(x, self.divisor, self.leakyrelu_negative_slope)
        
        return x