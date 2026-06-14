import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_add_hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// HardSwish(x) = x * min(max(x + 3, 0), 6) / 6
__device__ float hardswish_activation(float x) {
    return x * fminf(fmaxf(x + 3.0f, 0.0f), 6.0f) / 6.0f;
}

__global__ void conv_transpose_add_hardswish_kernel(
    const float* conv_out_ptr, const float* add_input_ptr, float* out_ptr,
    int N, int C, int D, int H, int W, int total_elements) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float conv_val = conv_out_ptr[idx];
        float add_val = add_input_ptr[idx];
        
        float sum_val = conv_val + add_val;
        out_ptr[idx] = sum_val * hardswish_activation(sum_val);
    }
}

torch::Tensor conv_transpose_add_hardswish_hip(
    torch::Tensor conv_out, torch::Tensor add_input) {

    // Ensure tensors are on the same device and are contiguous
    TORCH_CHECK(conv_out.is_cuda() && add_input.is_cuda(), "Inputs must be CUDA tensors.");
    TORCH_CHECK(conv_out.is_contiguous() && add_input.is_contiguous(), "Inputs must be contiguous.");

    auto size = conv_out.numel();
    auto out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hipLaunchKernelGGL(conv_transpose_add_hardswish_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0,
                       conv_out.data_ptr<float>(), add_input.data_ptr<float>(), out.data_ptr<float>(),
                       conv_out.size(0), conv_out.size(1), conv_out.size(2), conv_out.size(3), conv_out.size(4), size);

    return out;
}
"""

conv_transpose_add_hardswish = load_inline(
    name="conv_transpose_add_hardswish",
    cpp_sources=conv_transpose_add_hardswish_cpp_source,
    functions=["conv_transpose_add_hardswish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.custom_op = conv_transpose_add_hardswish

    def forward(self, x, add_input):
        x = self.conv_transpose(x)
        x = x + self.bias
        return self.custom_op.conv_transpose_add_hardswish_hip(x, add_input)