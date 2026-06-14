import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_sum_residual_add_multiply_residual_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose_sum_residual_add_multiply_residual_add_kernel(
    const float* conv_out_ptr, const float* bias_ptr, const float* original_x_ptr, float* out_ptr,
    int N, int C, int D, int H, int W) {

    int total_elements = N * C * D * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        int c_idx = idx / (D * H * W);
        int dhw_idx = idx % (D * H * W);

        float conv_out_val = conv_out_ptr[idx];
        float bias_val = bias_ptr[c_idx * D * H * W + dhw_idx];
        float original_x_val = original_x_ptr[idx];

        // x = conv_out + bias
        float x_after_bias = conv_out_val + bias_val;
        
        // x = x_after_bias + original_x
        float x_after_first_add = x_after_bias + original_x_val;
        
        // x = x_after_first_add * original_x
        float x_after_mul = x_after_first_add * original_x_val;
        
        // x = x_after_mul + original_x
        out_ptr[idx] = x_after_mul + original_x_val;
    }
}

torch::Tensor conv_transpose_sum_residual_add_multiply_residual_add_hip(
    torch::Tensor conv_out, torch::Tensor bias, torch::Tensor original_x) {

    auto size = conv_out.sizes();
    auto out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int total_elements = size[0] * size[1] * size[2] * size[3] * size[4];
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_transpose_sum_residual_add_multiply_residual_add_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(), bias.data_ptr<float>(), original_x.data_ptr<float>(), out.data_ptr<float>(),
        size[0], size[1], size[2], size[3], size[4]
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
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_op = conv_transpose_sum_residual_add_multiply_residual_add

    def forward(self, x):
        x = self.conv_transpose(x)
        original_x = x.clone().detach()
        return self.fused_op.conv_transpose_sum_residual_add_multiply_residual_add_hip(x, self.bias, original_x)