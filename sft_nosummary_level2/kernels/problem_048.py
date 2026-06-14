import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_scaling_tanh_multiply_sigmoid_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf

__global__ void conv3d_scaling_tanh_multiply_sigmoid_kernel(
    const float* conv_out_ptr, const float* scaling_factor_ptr, const float* bias_ptr, float* out_ptr,
    int N, int C, int D, int H, int W) {

    int total_elements = N * C * D * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c_idx = (idx / (D * H * W)) % C;
        int c_idx = (idx / ((long long)D * H * W)) % C;

        float val = conv_out_ptr[idx];
        
        // x = x * self.scaling_factor
        val = val * scaling_factor_ptr[c_idx];
        
        // x = torch.tanh(x)
        val = tanhf(val);
        
        // x = x * self.bias
        val = val * bias_ptr[c_idx];
        
        // x = torch.sigmoid(x)
        val = 1.0f / (1.0f + expf(-val));
        
        out_ptr[idx] = val;
    }
}

torch::Tensor conv3d_scaling_tanh_multiply_sigmoid_hip(
    torch::Tensor conv_out, torch::Tensor scaling_factor, torch::Tensor bias) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    scaling_factor = scaling_factor.contiguous();
    bias = bias.contiguous();

    auto N = conv_out.size(0);
    auto C = conv_out.size(1);
    auto D = conv_out.size(2);
    auto H = conv_out.size(3);
    auto W = conv_out.size(4);

    auto out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int total_elements = N * C * D * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv3d_scaling_tanh_multiply_sigmoid_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(), scaling_factor.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        N, C, D, H, W);

    return out;
}
"""

conv3d_scaling_tanh_multiply_sigmoid = load_inline(
    name="conv3d_scaling_tanh_multiply_sigmoid",
    cpp_sources=conv3d_scaling_tanh_multiply_sigmoid_cpp_source,
    functions=["conv3d_scaling_tanh_multiply_sigmoid_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor_val, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.scaling_factor = nn.Parameter(torch.randn(bias_shape))
        self.bias = nn.Parameter(torch.randn(bias_shape)) 
        self.custom_op = conv3d_scaling_tanh_multiply_sigmoid

    def forward(self, x):
        x = self.conv(x)
        return self.custom_op.conv3d_scaling_tanh_multiply_sigmoid_hip(x, self.scaling_factor, self.bias)