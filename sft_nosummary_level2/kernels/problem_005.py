import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_subtract_tanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void conv_transpose_subtract_tanh_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int K, int stride, int padding, int output_padding) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                int h_in_start = h_out * stride - padding;
                int w_in_start = w_out * stride - padding;

                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_in = h_in_start + k_h;
                        int w_in = w_in_start + k_w;

                        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            int input_idx = n_idx * C_in * H_in * W_in +
                                            c_idx % C_in * H_in * W_in +
                                            h_in * W_in + w_in;
                            int weight_idx = c_idx * C_in * K * K +
                                             c_idx % C_in * K * K +
                                             k_h * K + k_w;
                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }

                int output_idx = n_idx * C_out * H_out * W_out +
                                 c_idx * H_out * W_out + h_out * W_out + w_out;
                float bias_val = bias[c_idx];
                output[output_idx] = tanhf(sum - bias_val);
            }
        }
    }
}

torch::Tensor conv_transpose_subtract_tanh_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int K, int stride, int padding, int output_padding) {

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Example block size, adjust for optimal performance
    const int block_size_y = 16; // Example block size, adjust for optimal performance
    const dim3 blocks((N + block_size_x - 1) / block_size_x, (C_out + block_size_y - 1) / block_size_y);
    const dim3 threads(block_size_x, block_size_y);

    conv_transpose_subtract_tanh_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, H_out, W_out, K, stride, padding, output_padding);

    return output;
}
"""

conv_transpose_subtract_tanh = load_inline(
    name="conv_transpose_subtract_tanh",
    cpp_sources=conv_transpose_subtract_tanh_cpp_source,
    functions=["conv_transpose_subtract_tanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.conv_transpose_subtract_tanh = conv_transpose_subtract_tanh

    def forward(self, x):
        # Get parameters from the PyTorch layer for the custom kernel
        weight = self.conv_transpose.weight
        bias = self.bias
        stride = self.conv_transpose.stride[0]
        padding = self.conv_transpose.padding[0]
        output_padding = self.conv_transpose.output_padding[0]

        # Get input dimensions
        N, C_in, H_in, W_in = x.size()
        C_out = self.conv_transpose.out_channels
        K = self.conv_transpose.kernel_size[0]

        # Calculate output dimensions (PyTorch's formula for ConvTranspose2d)
        H_out = (H_in - 1) * stride - 2 * padding + K + output_padding
        W_out = (W_in - 1) * stride - 2 * padding + K + output_padding

        # Call the custom HIP kernel
        return self.conv_transpose_subtract_tanh.conv_transpose_subtract_tanh_hip(
            x, weight, bias,
            N, C_in, H_in, W_in,
            C_out, H_out, W_out,
            K, stride, padding, output_padding
        )