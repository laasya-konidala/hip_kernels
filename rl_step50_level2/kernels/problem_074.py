import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for element-wise multiplication
elementwise_mul_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_mul_kernel(const float* input, const float* multiplier, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * multiplier[idx];
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor elementwise_mul_hip(torch::Tensor input, torch::Tensor multiplier) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    multiplier = multiplier.contiguous();

    // Get the total number of elements
    auto size = input.numel();

    // Create an output tensor with the same shape and data type as the input
    auto output = torch::zeros_like(input);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    elementwise_mul_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        multiplier.data_ptr<float>(),// Pointer to multiplier data
        output.data_ptr<float>(),    // Pointer to output data
        size                         // Total number of elements
    );

    return output;
}
"""

# Load the HIP kernel and its C++ wrapper function
elementwise_mul = load_inline(
    name="elementwise_mul",
    cpp_sources=elementwise_mul_cpp_source,
    functions=["elementwise_mul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, applies LeakyReLU, multiplies by a learnable parameter, 
    applies LeakyReLU again, and performs a max pooling operation.
    The element-wise multiplication is replaced with a custom HIP kernel for potential performance gain.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the multiplier parameter and move it to the GPU
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape)).cuda()
        # Initialize the LeakyReLU activation function
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        # Initialize the max pooling layer and move it to the GPU
        self.max_pool = nn.MaxPool3d(kernel_size=2).cuda()
        
        # Store a reference to the custom element-wise multiplication function
        self.elementwise_mul = elementwise_mul

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Apply the first LeakyReLU activation
        x = self.leaky_relu(x)
        
        # Perform element-wise multiplication using the custom HIP kernel
        # The multiplier tensor needs to be broadcasted to match the shape of x
        # For a 5D tensor (N, C, D, H, W), a 4D multiplier (C, 1, 1, 1) needs to be expanded to (N, C, D, H, W)
        # PyTorch's broadcasting rules handle this automatically when using the '*' operator,
        # but we need to ensure the multiplier is on the same device as x for the kernel.
        x = self.elementwise_mul.elementwise_mul_hip(x, self.multiplier)
        
        # Apply the second LeakyReLU activation
        x = self.leaky_relu(x)
        
        # Perform max pooling operation
        x = self.max_pool(x)
        
        return x

batch_size = 16
in_channels = 16
out_channels = 32
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
multiplier_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape]