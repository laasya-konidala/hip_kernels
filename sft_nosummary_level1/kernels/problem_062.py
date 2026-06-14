import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output,
                              int N, int C_in, int H_in, int W_in,
                              int C_out, int K_h, int K_w,
                              int S_h, int S_w, int P_h, int P_w,
                              int D_h, int D_w, int G) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int g_idx = c_out_idx / (C_out / G);
        int c_in_start = g_idx * (C_in / G);
        int c_in_end = c_in_start + (C_in / G);

        for (int h_out = 0; h_out < (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h + 1; ++h_out) {
            for (int w_out = 0; w_out < (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w + 1; ++w_out) {
                float sum = 0.0f;
                int h_in_base = h_out * S_h - P_h;
                int w_in_base = w_out * S_w - P_w;

                for (int c_in_idx = c_in_start; c_in_idx < c_in_end; ++c_in_idx) {
                    for (int k_h = 0; k_h < K_h; ++k_h) {
                        for (int k_w = 0; k_w < K_w; ++k_w) {
                            int h_in = h_in_base + k_h * D_h;
                            int w_in = w_in_base + k_w * D_w;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in_idx * H_in * W_in +
                                                h_in * W_in + w_in;
                                int weight_idx = c_out_idx * (C_in / G) * K_h * K_w +
                                                 (c_in_idx - c_in_start) * K_h * K_w +
                                                 k_h * K_w + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }

                int output_idx = n_idx * C_out * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h + 1 *
                                 c_out_idx * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h + 1 +
                                 h_out * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w + 1 + w_out;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv2d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride_h, int stride_w, int padding_h, int padding_w,
                         int dilation_h, int dilation_w, int groups) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Calculate output dimensions based on PyTorch's conv2d formula
    int H_out = (H_in + 2 * padding_h - dilation_h * (K_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (K_w - 1) - 1) / stride_w + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Define grid and block dimensions for kernel launch
    dim3 grid(N, C_out);
    const int block_size = 256; // A common block size, adjust for optimal performance
    dim3 block(block_size);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv2d_kernel,
                       grid,
                       block,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0); // stream (0 for default stream)

    return output;
}
"""

conv2d_hip_module = load_inline(
    name="conv2d_hip_module",
    cpp_sources=conv2d_cpp_source,
    functions=["conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
        # Store the custom HIP function
        self.conv2d_hip_func = conv2d_hip_module.conv2d_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract parameters from the original nn.Conv2d layer
        weight = self.conv2d.weight
        bias = self.conv2d.bias
        stride = self.conv2d.stride
        padding = self.conv2d.padding
        dilation = self.conv2d.dilation
        groups = self.conv2d.groups

        # Call the custom HIP convolution function
        output = self.conv2d_hip_func(x, weight, stride[0], stride[1], padding[0], padding[1], dilation[0], dilation[1], groups)

        # Add bias if it exists
        if bias is not None:
            output = output + bias.view(1, -1, 1, 1).expand_as(output)

        return output