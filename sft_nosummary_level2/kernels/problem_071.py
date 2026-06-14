import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_divide_leakyrelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void conv_divide_leakyrelu_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int stride, int padding, int divisor, float negative_slope) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int H_out = (H_in - K + 2 * padding) / stride + 1;
        int W_out = (W_in - K + 2 * padding) / stride + 1;

        for (int h_out_idx = threadIdx.x; h_out_idx < H_out; h_out_idx += blockDim.x) {
            for (int w_out_idx = threadIdx.y; w_out_idx < W_out; w_out_idx += blockDim.y) {
                float sum = 0.0f;
                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in_idx = h_out_idx * stride + k_h - padding;
                            int w_in_idx = w_out_idx * stride + k_w - padding;

                            if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in_idx * H_in * W_in +
                                                h_in_idx * W_in + w_in_idx;
                                int weight_idx = c_out_idx * C_in * K * K +
                                                 c_in_idx * K * K +
                                                 k_h * K + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                sum /= divisor;

                int output_idx = n_idx * C_out * H_out * W_out +
                                 c_out_idx * H_out * W_out +
                                 h_out_idx * W_out + w_out_idx;
                output[output_idx] = (sum > 0.0f) ? sum : sum * negative_slope;
            }
        }
    }
}

torch::Tensor conv_divide_leakyrelu_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int divisor,
    float negative_slope) {

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    auto C_out = weight.size(0);
    auto K = weight.size(2); // Assuming square kernel

    int H_out = (H_in - K + 2 * padding) / stride + 1;
    int W_out = (W_in - K + 2 * padding) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Threads per block in X dimension
    const int block_size_y = 16; // Threads per block in Y dimension
    dim3 threads(block_size_x, block_size_y);
    dim3 blocks(N, C_out);

    conv_divide_leakyrelu_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, stride, padding, divisor, negative_slope);

    return output;
}
"""

conv_divide_leakyrelu = load_inline(
    name="conv_divide_leakyrelu",
    cpp_sources=conv_divide_leakyrelu_cpp_source,
    functions=["conv_divide_leakyrelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.negative_slope = 0.01
        self.stride = 1
        self.padding = kernel_size // 2

        # Store the weight tensor from the convolution layer for the custom kernel
        self.register_buffer('conv_weight', self.conv.weight)

    def forward(self, x):
        # Call the custom HIP kernel for fused convolution, division, and LeakyReLU
        return conv_divide_leakyrelu.conv_divide_leakyrelu_hip(
            x,
            self.conv_weight,
            self.stride,
            self.padding,
            self.divisor,
            self.negative_slope
        )