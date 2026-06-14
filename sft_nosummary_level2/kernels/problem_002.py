import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_bias_add_clamp_scaling_clamp_divide_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fminf, fmaxf

__global__ void conv_transpose_bias_add_clamp_scaling_clamp_divide_kernel(
    const float* conv_out_ptr, const float* bias_ptr, float* out_ptr,
    int N, int C, int H, int W, int scaling_factor) {

    int total_elements = N * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For a tensor (N, C, H, W) flattened row-major, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c = (idx / (H * W)) % C;
        int c_idx = (idx / (H * W)) % C;

        float val = conv_out_ptr[idx] + bias_ptr[c_idx];
        
        // First clamp (min=0.0, max=1.0)
        val = fmaxf(0.0f, fminf(1.0f, val));
        
        // Scale by scaling_factor
        val = val * scaling_factor;
        
        // Second clamp (min=0.0, max=1.0)
        val = fmaxf(0.0f, fminf(1.0f, val));
        
        // Divide by scaling_factor
        val = val / scaling_factor;
        
        out_ptr[idx] = val;
    }
}

torch::Tensor conv_transpose_bias_add_clamp_scaling_clamp_divide_hip(
    torch::Tensor conv_out, torch::Tensor bias, float scaling_factor) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    bias = bias.contiguous();

    // Get dimensions of the output from conv_transpose
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int H = conv_out.size(2);
    int W = conv_out.size(3);

    // Output tensor will have the same shape as conv_out
    auto out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int total_elements = N * C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    hipLaunchKernelGGL(conv_transpose_bias_add_clamp_scaling_clamp_divide_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0,
                       conv_out.data_ptr<float>(),
                       bias.data_ptr<float>(),
                       out.data_ptr<float>(),
                       N, C, H, W,
                       static_cast<int>(scaling_factor));

    return out;
}
"""

conv_transpose_bias_add_clamp_scaling_clamp_divide = load_inline(
    name="conv_transpose_bias_add_clamp_scaling_clamp_divide",
    cpp_sources=conv_transpose_bias_add_clamp_scaling_clamp_divide_cpp_source,
    functions=["conv_transpose_bias_add_clamp_scaling_clamp_divide_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape)) 
        self.scaling_factor = scaling_factor
        self.fused_op = conv_transpose_bias_add_clamp_scaling_clamp_divide

    def forward(self, x):
        x = self.conv_transpose(x)
        return self.fused_op.conv_transpose_bias_add_clamp_scaling_clamp_divide_hip(x, self.bias, self.scaling_factor)