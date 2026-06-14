import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void conv_transpose2d_kernel(
    const float* input, const float* weight, float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        for (int h_out = 0; h_out < H_in * S_h - 2 * P_h + K_h; ++h_out) {
            for (int w_out = 0; w_out < W_in * S_w - 2 * P_w + K_w; ++w_out) {
                float sum = 0.0f;
                for (int c_in = 0; c_in < C_in; ++c_in) {
                    for (int k_h = 0; k_h < K_h; ++k_h) {
                        for (int k_w = 0; k_w < K_w; ++k_w) {
                            int h_in = (h_out - k_h + P_h * 2) / S_h;
                            int w_in = (w_out - k_w + P_w * 2) / S_w;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in * H_in * W_in +
                                                h_in * W_in + w_in;
                                int weight_idx = c_idx * C_in * K_h * K_w +
                                                 c_in * K_h * K_w +
                                                 k_h * K_w + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                int output_idx = n_idx * C_out * (H_in * S_h - 2 * P_h + K_h) * (W_in * S_w - 2 * P_w + K_w) +
                                 c_idx * (H_in * S_h - 2 * P_h + K_h) * (W_in * S_w - 2 * P_w + K_w) +
                                 h_out * (W_in * S_w - 2 * P_w + K_w) + w_out;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input, torch::Tensor weight,
    int S_h, int S_w,
    int P_h, int P_w) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Calculate output dimensions based on the formula:
    // output_height = (input_height - 1) * stride[0] - 2 * padding[0] + kernel_size[0]
    // output_width = (input_width - 1) * stride[1] - 2 * padding[1] + kernel_size[1]
    int H_out = H_in * S_h - 2 * P_h + K_h;
    int W_out = W_in * S_w - 2 * P_w + K_w;

    // Create the output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 32;
    const int block_size_y = 8;
    const dim3 blocks(N, C_out);
    const dim3 threads(block_size_x, block_size_y);

    conv_transpose2d_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        S_h, S_w,
        P_h, P_w);

    return output;
}
"""

conv_transpose2d = load_inline(
    name="conv_transpose2d",
    cpp_sources=conv_transpose2d_cpp_source,
    functions=["conv_transpose2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose2d_op = conv_transpose2d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        self.bias = nn.Parameter(torch.randn(out_channels)) if bias else None
        self.stride = stride
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.conv_transpose2d_op.conv_transpose2d_hip(x, self.weight, self.stride[0], self.stride[1], self.padding[0], self.padding[1])
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1)
        return output