import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_sum_residual_add_multiply_residual_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void conv_transpose_sum_residual_add_multiply_residual_add_kernel(
    const float* conv_out_ptr, const float* bias_ptr, const float* original_x_ptr, float* out_ptr,
    int N, int C, int D, int H, int W) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        // Calculate the flattened index for NCDHW tensor
        int w_idx = idx % W;
        int h_idx = (idx / W) % H;
        int d_idx = (idx / (W * H)) % D;
        int c_idx = (idx / (W * H * D)) % C;
        int n_idx = idx / (W * H * D * C);

        // Calculate the linear index for the current element
        int linear_idx = n_idx * (C * D * H * W) + c_idx * (D * H * W) + d_idx * (H * W) + h_idx * W + w_idx;

        float conv_out_val = conv_out_ptr[linear_idx];
        float bias_val = bias_ptr[linear_idx];
        float original_x_val = original_x_ptr[linear_idx];

        // x = x + self.bias
        float x_val = conv_out_val + bias_val;

        // x = x + original_x
        x_val = x_val + original_x_val;

        // x = x * original_x
        x_val = x_val * original_x_val;

        // x = x + original_x
        x_val = x_val + original_x_val;

        out_ptr[linear_idx] = x_val;
    }
}

torch::Tensor conv_transpose_sum_residual_add_multiply_residual_add_hip(
    torch::Tensor conv_out, torch::Tensor bias, torch::Tensor original_x) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    bias = bias.contiguous();
    original_x = original_x.contiguous();

    // Get dimensions from the input tensors
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Create an output tensor with the same shape and data type as the input 'conv_out'
    auto out = torch::zeros_like(conv_out);

    // Calculate kernel launch parameters
    int total_elements = N * C * D * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_sum_residual_add_multiply_residual_add_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // conv_out_ptr
        bias.data_ptr<float>(),         // bias_ptr
        original_x.data_ptr<float>(),   // original_x_ptr
        out.data_ptr<float>(),          // out_ptr
        N, C, D, H, W                   // dimensions
    );

    return out;
}
"""

conv_transpose_sum_residual_add_multiply_residual_add = load_inline(
    name="conv_transpose_sum_residual_add_multiply_residual_add",
    cpp_sources=conv_transpose_sum_residual_add_multiply_residual_add_cpp_source,
    functions=["conv_transpose_sum_residual_add_multiply_residual_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a 3D transposed convolution, followed by a sum, 
    a residual add, a multiplication, and another residual add, using custom HIP kernels."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.custom_kernel = conv_transpose_sum_residual_add_multiply_residual_add

    def forward(self, x):
        # Perform the transposed convolution operation
        x_conv_transpose = self.conv_transpose(x)
        
        # The original_x tensor is used multiple times in the subsequent operations
        original_x = x_conv_transpose.clone().detach()

        # Call the custom HIP kernel for the sequence of operations:
        # x = x + self.bias
        # x = x + original_x
        # x = x * original_x
        # x = x + original_x
        x_final = self.custom_kernel.conv_transpose_sum_residual_add_multiply_residual_add_hip(x_conv_transpose, self.bias, original_x)
        
        return x_final

batch_size = 16
in_channels = 32
out_channels = 64
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
output_padding = 1
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape]