import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused element-wise multiplication of tanh(softplus(x)) and x
fused_tanh_softplus_mul_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf

// Helper function for softplus activation: softplus(x) = log(1 + exp(x))
__device__ float softplus_activation(float x) {
    return logf(1.0f + expf(x));
}

// Fused kernel for element-wise multiplication of tanh(softplus(x)) and x
__global__ void fused_tanh_softplus_mul_kernel(const float* x_ptr, float* out_ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x_val = x_ptr[idx];
        
        // Calculate softplus(x_val)
        float softplus_val = softplus_activation(x_val);
        
        // Calculate tanhf(softplus_val)
        float tanhf_val = tanhf(softplus_val);
        
        // Perform element-wise multiplication: tanhf_val * x_val
        out_ptr[idx] = tanhf_val * x_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_tanh_softplus_mul_hip(torch::Tensor x) {
    // Ensure the input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get the total number of elements
    auto size = x.numel();

    // Create an output tensor with the same shape and data type as the input
    auto out = torch::zeros_like(x);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_tanh_softplus_mul_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),     // Input data pointer
        out.data_ptr<float>(),    // Output data pointer
        size                      // Total number of elements
    );

    return out;
}
"""

# Load the fused HIP kernel
fused_tanh_softplus_mul = load_inline(
    name="fused_tanh_softplus_mul",
    cpp_sources=fused_tanh_softplus_mul_cpp_source,
    functions=["fused_tanh_softplus_mul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, applies a fused activation (tanh(softplus(x)) * x),
    and then applies Batch Normalization using a custom HIP kernel for the activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the CUDA device
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the batch normalization layer and move it to the CUDA device
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum).cuda()
        
        # Store the loaded fused HIP kernel for activation
        self.fused_activation = fused_tanh_softplus_mul

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Apply the fused activation using the custom HIP kernel
        x = self.fused_activation.fused_tanh_softplus_mul_hip(x)
        
        # Apply Batch Normalization
        x = self.bn(x)
        
        return x