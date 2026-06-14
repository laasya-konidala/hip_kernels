import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_hardswish_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Helper function for ReLU
__device__ inline float relu_activation(float x) {
    return fmaxf(0.0f, x);
}

// Helper function for Hardswish
__device__ inline float hardswish_activation(float x) {
    // Hardswish(x) = x * min(max(x + 3, 0), 6) / 6
    // This is a piecewise linear function that approximates ReLU6(x) / 6 * x
    float y_plus_3 = x + 3.0f;
    // Equivalent to torch.clamp(y_plus_3, 0, 6)
    float relu6_val = fmaxf(0.0f, fminf(6.0f, y_plus_3));
    return x * relu6_val / 6.0f;
}

// Fused kernel for Hardswish and ReLU activation.
// This kernel takes an input tensor, applies Hardswish, and then ReLU to each element.
__global__ void fused_hardswish_relu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // Apply Hardswish activation
        val = hardswish_activation(val);
        
        // Apply ReLU activation
        val = relu_activation(val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the fused Hardswish and ReLU kernel.
torch::Tensor fused_hardswish_relu_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Create an output tensor with the same shape and data type as the input.
    auto output = torch::empty_like(input);

    // Get the total number of elements in the tensor.
    auto size = input.numel();

    // Define block and grid dimensions for kernel launch.
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel.
    // The kernel expects raw pointers to float data.
    fused_hardswish_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size
    );

    return output;
}
"""

fused_hardswish_relu = load_inline(
    name="fused_hardswish_relu",
    cpp_sources=conv2d_hardswish_relu_cpp_source,
    functions=["fused_hardswish_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a convolution, then a fused Hardswish and ReLU activation using a custom HIP kernel."""
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the CUDA device.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store the loaded inline extension for fused Hardswish and ReLU.
        self.fused_hardswish_relu = fused_hardswish_relu

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation.
        x = self.conv(x)

        # Call the fused HIP kernel for Hardswish and ReLU activation.
        x = self.fused_hardswish_relu.fused_hardswish_relu_hip(x)
        
        return x