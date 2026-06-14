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

__global__ void conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int D_h, int D_w) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int h_out_start = n_idx * C_out * H_in * W_in + c_out_idx * H_in * W_in;
        for (int h_out = 0; h_out < H_in; ++h_out) {
            for (int w_out = 0; w_out < W_in; ++w_out) {
                int h_out_idx = h_out_start + h_out * W_in + w_out;
                float sum = 0.0f;
                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    int weight_base_offset = c_out_idx * C_in * K_h * K_w + c_in_idx * K_h * K_w;
                    for (int k_h = 0; k_h < K_h; ++k_h) {
                        for (int k_w = 0; k_w < K_w; ++k_w) {
                            int h_in = h_out * S_h - P_h + k_h * D_h;
                            int w_in = w_out * S_w - P_w + k_w * D_w;
                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in + c_in_idx * H_in * W_in + h_in * W_in + w_in;
                                int weight_idx = weight_base_offset + k_h * K_w + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                output[h_out_idx] = sum;
            }
        }
    }
}

torch::Tensor conv2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w) {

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

    // Create output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    dim3 blocks(N, C_out);
    dim3 threads(block_size);

    // Launch the HIP kernel
    conv2d_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w);

    return output;
}
"""

conv2d = load_inline(
    name="conv2d",
    cpp_sources=conv2d_cpp_source,
    functions=["conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1]))
        if bias:
            self.conv2d_bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.conv2d_bias = None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the convolution operation
        output = conv2d.conv2d_hip(x, self.conv2d_weight, self.stride, self.stride, self.padding[0], self.padding[1], self.dilation[0], self.dilation[1])
        
        # Add bias if it exists
        if self.conv2d_bias is not None:
            output = output + self.conv2d_bias.view(1, -1, 1, 1)
        
        return output