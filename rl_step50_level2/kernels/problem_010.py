import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for element-wise Hardtanh
hardtanh_kernel_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

// Hardtanh kernel
// Applies the hardtanh function element-wise: max(min_val, min(max_val, x))
__global__ void hardtanh_kernel(const float* input, float* output, int size, float min_val, float max_val) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = fmaxf(min_val, fminf(max_val, input[idx]));
    }
}

// PyTorch wrapper for hardtanh_kernel
torch::Tensor hardtanh_hip(torch::Tensor input, float min_val, float max_val) {
    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get the total number of elements
    auto size = input.numel();

    // Create an output tensor with the same shape and type as input
    auto output = torch::empty_like(input);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    hardtanh_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        min_val,
        max_val
    );

    return output;
}
"""

# Load the HIP hardtanh kernel
hardtanh_hip_module = load_inline(
    name="hardtanh_hip_module",
    cpp_sources=hardtanh_kernel_source,
    functions=["hardtanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, followed by max pooling,
    a custom HIP hardtanh activation, mean operation, and tanh activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        # Initialize the max pooling layer and move it to the GPU
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride).cuda()
        
        # Store the hardtanh parameters to pass to the custom kernel
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max
        
        # Store a reference to the custom hardtanh HIP function
        self.hardtanh_op = hardtanh_hip_module.hardtanh_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Perform the max pooling operation
        x = self.maxpool(x)
        
        # Apply the custom HIP hardtanh activation
        x = self.hardtanh_op(x, self.hardtanh_min, self.hardtanh_max)
        
        # Perform the mean operation along dimensions 2 and 3, keeping the dimensions
        x = torch.mean(x, dim=(2, 3), keepdim=True)
        
        # Apply the tanh activation function
        x = torch.tanh(x)
        
        return x

batch_size = 128
in_channels  = 64  
out_channels = 64  
height = width = 256  
kernel_size  = 3
stride = 1
padding = 1
maxpool_kernel_size = 2
maxpool_stride = 2
hardtanh_min = -1
hardtanh_max = 1

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max]