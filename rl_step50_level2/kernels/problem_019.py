import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# HIP kernel for GELU activation
gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff

__global__ void gelu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // GELU activation: x = 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        output[idx] = 0.5f * input[idx] * (1.0f + erff(input[idx] * INV_SQRT2_F));
    }
}

torch::Tensor gelu_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);

    return output;
}
"""

# Load the GELU HIP kernel
gelu = load_inline(
    name="gelu",
    cpp_sources=gelu_cpp_source,
    functions=["gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, applies a custom GELU
    (using a HIP kernel), and normalizes with GroupNorm.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, groups, num_groups):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride).cuda()
        # Initialize the group normalization layer and move it to the GPU
        self.group_norm = nn.GroupNorm(num_groups=num_groups, num_channels=out_channels).cuda()
        
        # Store a reference to the custom GELU HIP function
        self.gelu_hip = gelu.gelu_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Apply the custom GELU activation using the HIP kernel
        x = self.gelu_hip(x)
        
        # Apply group normalization
        x = self.group_norm(x)
        
        return x

batch_size   = 128  
in_channels  = 64  
out_channels = 64  
height = width = 256  
kernel_size  = 3
stride       = 1
groups = 8
num_groups = 8

def get_inputs():
    return [torch.rand(batch_size, in_channels, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, groups, num_groups]