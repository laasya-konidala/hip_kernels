import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source for fused subtraction-tanh-subtraction
fused_sub_tanh_sub_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

// Fused kernel for element-wise subtraction, Tanh activation, and another element-wise subtraction.
// This kernel takes an input tensor, subtracts a first constant value from each element,
// applies the Tanh activation function, and then subtracts a second constant value.
__global__ void fused_sub_tanh_sub_kernel(const float* input, float* output, int size,
                                           float subtract1_value, float subtract2_value) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // 1. Subtract the first value
        val = val - subtract1_value;
        
        // 2. Apply Tanh activation
        val = tanhf(val);
        
        // 3. Subtract the second value
        val = val - subtract2_value;
        
        output[idx] = val;
    }
}

// PyTorch C++ wrapper function that launches the HIP kernel
torch::Tensor fused_sub_tanh_sub_hip(torch::Tensor input, float subtract1_value, float subtract2_value) {
    // Ensure the input tensor is on the CUDA device and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous().cuda();
    
    // Get the total number of elements in the input tensor
    auto size = input.numel();
    
    // Create an output tensor with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_sub_tanh_sub_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        size,                        // Total number of elements
        subtract1_value,             // First value to subtract
        subtract2_value              // Second value to subtract
    );

    return output;
}
"""

# Load the fused HIP kernel using torch.utils.cpp_extension.load_inline
fused_sub_tanh_sub = load_inline(
    name="fused_sub_tanh_sub",
    cpp_sources=fused_sub_tanh_sub_cpp_source,
    functions=["fused_sub_tanh_sub_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused subtraction-tanh-subtraction,
    and finally average pooling using custom HIP kernels.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the CUDA device
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store subtraction values to be passed to the fused kernel
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        
        # Initialize the average pooling layer and move it to the CUDA device
        self.avgpool = nn.AvgPool2d(kernel_size_pool).cuda()
        
        # Store the loaded fused HIP kernel for subtraction-tanh-subtraction
        self.fused_sub_tanh_sub = fused_sub_tanh_sub

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for subtraction-tanh-subtraction
        x = self.fused_sub_tanh_sub.fused_sub_tanh_sub_hip(x, self.subtract1_value, self.subtract2_value)
        
        # Perform average pooling operation (PyTorch's optimized implementation)
        x = self.avgpool(x)
        
        return x