import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for element-wise addition of a scalar weight
elementwise_add_scalar_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_scalar_kernel(const float* input, float* output, float scalar_weight, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] + scalar_weight;
    }
}

torch::Tensor elementwise_add_scalar_hip(torch::Tensor input, float scalar_weight) {
    auto size = input.numel();
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_scalar_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scalar_weight, size);

    return output;
}
"""

elementwise_add_scalar = load_inline(
    name="elementwise_add_scalar",
    cpp_sources=elementwise_add_scalar_cpp_source,
    functions=["elementwise_add_scalar_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, followed by a fused
    element-wise scalar addition, layer normalization, average pooling, and GELU activation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Store the scalar weight for element-wise addition
        self.sum_weight = sum_weight
        # Initialize the layer normalization layer and move it to the GPU
        self.norm = nn.LayerNorm(norm_shape).cuda()
        # Initialize the average pooling layer and move it to the GPU
        self.avg_pool = nn.AvgPool3d(kernel_size=pool_kernel_size).cuda()
        # Initialize the GELU activation function and move it to the GPU
        self.gelu = nn.GELU().cuda()
        
        # Store the loaded inline extension for element-wise scalar addition
        self.elementwise_add_scalar = elementwise_add_scalar

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D transposed convolution operation
        x = self.conv_transpose(x)
        
        # Perform the fused element-wise scalar addition using the custom HIP kernel
        x = self.elementwise_add_scalar.elementwise_add_scalar_hip(x, self.sum_weight)
        
        # Perform layer normalization
        x = self.norm(x)
        
        # Perform average pooling
        x = self.avg_pool(x)
        
        # Perform GELU activation
        x = self.gelu(x)
        
        return x