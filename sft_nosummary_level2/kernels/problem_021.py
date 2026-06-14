import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_bias_scale_sigmoid_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void conv_bias_scale_sigmoid_kernel(
    const float* input, const float* weight, const float* bias, const float* scale,
    float* output, int N, int C_in, int H_in, int W_in, int C_out, int K, int stride, int padding) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int H_out = (H_in - K + 2 * padding) / stride + 1;
        int W_out = (W_in - K + 2 * padding) / stride + 1;

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                int output_idx = n_idx * C_out * H_out * W_out +
                                 c_out_idx * H_out * W_out +
                                 h_out * W_out + w_out;

                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in = h_out * stride + k_h - padding;
                            int w_in = w_out * stride + k_w - padding;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                               c_in_idx * H_in * W_in +
                                               h_in * W_in + w_in;
                                int weight_idx = c_out_idx * C_in * K * K +
                                                c_in_idx * K * K +
                                                k_h * K + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }

                sum += bias[c_out_idx];
                sum *= scale[c_out_idx];
                output[output_idx] = 1.0f / (1.0f + expf(-sum));
            }
        }
    }
}

torch::Tensor conv_bias_scale_sigmoid_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scale,
    int K, int stride, int padding) {

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);

    int H_out = (H_in - K + 2 * padding) / stride + 1;
    int W_out = (W_in - K + 2 * padding) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Example block size, can be tuned
    const int block_size_y = 16; // Example block size, can be tuned
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x, block_size_y);

    conv_bias_scale_sigmoid_kernel<<<grid, block>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), scale.data_ptr<float>(),
        output.data_ptr<float>(), N, C_in, H_in, W_in, C_out, K, stride, padding);

    return output;
}
"""

conv_bias_scale_sigmoid = load_inline(
    name="conv_bias_scale_sigmoid",
    cpp_sources=conv_bias_scale_sigmoid_cpp_source,
    functions=["conv_bias_scale_sigmoid_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, bias_shape, scale_shape):
        super(ModelNew, self).__init__()
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_channels)
        self.kernel_size = kernel_size
        self.stride = 1 # Default stride for nn.Conv2d is 1
        self.padding = kernel_size // 2 # Default padding for nn.Conv2d is kernel_size // 2

        self.conv_bias_scale_sigmoid_op = conv_bias_scale_sigmoid

    def forward(self, x):
        x = self.conv_bias_scale_sigmoid_op.conv_bias_scale_sigmoid_hip(
            x, self.conv_weight, self.bias, self.scale, self.kernel_size, self.stride, self.padding
        )
        x = self.group_norm(x)
        return x