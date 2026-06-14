import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_multiply_global_avg_pool_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose_multiply_global_avg_pool_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int H_in, int W_in, int C_out, int K, int S, int P, int OP,
    float multiplier) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        // Calculate output spatial dimensions
        int H_out = (H_in - 1) * S - 2 * P + K + OP;
        int W_out = (W_in - 1) * S - 2 * P + K + OP;

        float sum_val = 0.0f;
        int count = 0;

        // Perform transposed convolution and multiplication
        for (int h_in = 0; h_in < H_in; ++h_in) {
            for (int w_in = 0; w_in < W_in; ++w_in) {
                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_out = h_in * S - P + k_h;
                        int w_out = w_in * S - P + k_w;

                        if (h_out >= 0 && h_out < H_out && w_out >= 0 && w_out < W_out) {
                            float val = input[n_idx * C_in * H_in * W_in + c_idx * H_in * W_in + h_in * W_in + w_in] *
                                        weight[c_idx * C_in * K * K + n_idx * K * K + k_h * K + k_w];
                            sum_val += val;
                            count++;
                        }
                    }
                }
            }
        }

        if (bias != nullptr) {
            sum_val += bias[c_idx];
        }

        output[n_idx * C_out * H_out * W_out + c_idx * H_out * W_out] = sum_val * multiplier;
    }
}

__global__ void global_avg_pool_kernel(const float* input, float* output,
                                       int N, int C, int H_in, int W_in, int H_out, int W_out) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        float sum_val = 0.0f;
        int total_elements = H_in * W_in;

        for (int h = 0; h < H_in; ++h) {
            for (int w = 0; w < W_in; ++w) {
                sum_val += input[n_idx * C * H_in * W_in + c_idx * H_in * W_in + h * W_in + w];
            }
        }

        output[n_idx * C * H_out * W_out + c_idx * H_out * W_out] = sum_val / total_elements;
    }
}

torch::Tensor conv_transpose_multiply_global_avg_pool_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, int N, int C_in, int H_in, int W_in, int C_out, int K, int S, int P, int OP, float multiplier) {

    int H_out = (H_in - 1) * S - 2 * P + K + OP;
    int W_out = (W_in - 1) * S - 2 * P + K + OP;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 256;
    const int block_size_y = 1;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x, block_size_y);

    conv_transpose_multiply_global_avg_pool_kernel<<<grid, block>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.defined() ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(), N, C_in, H_in, W_in, C_out, K, S, P, OP, multiplier);

    return output;
}

torch::Tensor global_avg_pool_hip(torch::Tensor input, int N, int C, int H_in, int W_in, int H_out, int W_out) {
    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    const int block_size_x = 256;
    const int block_size_y = 1;
    const int num_blocks_x = N;
    const int num_blocks_y = C;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x, block_size_y);

    global_avg_pool_kernel<<<grid, block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C, H_in, W_in, H_out, W_out);

    return output;
}
"""

conv_transpose_multiply_global_avg_pool = load_inline(
    name="conv_transpose_multiply_global_avg_pool",
    cpp_sources=conv_transpose_multiply_global_avg_pool_cpp_source,
    functions=["conv_transpose_multiply_global_avg_pool_hip", "global_avg_pool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = multiplier
        self.conv_transpose_multiply_global_avg_pool = conv_transpose_multiply_global_avg_pool

    def forward(self, x):
        # Extract parameters for the custom kernel
        N, C_in, H_in, W_in = x.size()
        C_out = self.conv_transpose.out_channels
        K = self.conv_transpose.kernel_size[0]
        S = self.conv_transpose.stride[0]
        P = self.conv_transpose.padding[0]
        OP = self.conv_transpose.output_padding[0]

        # Call the fused kernel for transposed convolution, multiplication, and first global average pooling
        x = self.conv_transpose_multiply_global_avg_pool.conv_transpose_multiply_global_avg_pool_hip(
            x, self.conv_transpose.weight, self.conv_transpose.bias, N, C_in, H_in, W_in, C_out, K, S, P, OP, self.multiplier
        )

        # Call the custom kernel for the second global average pooling
        N, C, H_in, W_in = x.size()
        H_out = 1;
        W_out = 1;
        x = self.conv_transpose_multiply_global_avg_pool.global_avg_pool_hip(x, N, C, H_in, W_in, H_out, W_out)

        return x