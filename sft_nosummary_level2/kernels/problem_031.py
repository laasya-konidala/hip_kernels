import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_min_add_multiply_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void conv_min_add_multiply_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P,
    float constant_value,
    float scaling_factor) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int H_out = (H_in + 2 * P - K) / S + 1;
        int W_out = (W_in + 2 * P - K) / S + 1;

        int h_out_idx = threadIdx.x;
        int w_out_idx = threadIdx.y;

        if (h_out_idx < H_out && w_out_idx < W_out) {
            float sum = 0.0f;
            for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_in_idx = h_out_idx * S - P + k_h;
                        int w_in_idx = w_out_idx * S - P + k_w;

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

            sum = fminf(sum, constant_value);
            sum += bias[c_out_idx];
            sum *= scaling_factor;

            int output_idx = n_idx * C_out * H_out * W_out +
                             c_out_idx * H_out * W_out +
                             h_out_idx * W_out + w_out_idx;
            output[output_idx] = sum;
        }
    }
}

torch::Tensor conv_min_add_multiply_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int K, int S, int P,
    float constant_value,
    float scaling_factor) {

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    auto C_out = weight.size(0);

    int H_out = (H_in + 2 * P - K) / S + 1;
    int W_out = (W_in + 2 * P - K) / S + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const dim3 threads(block_size_x, block_size_y);
    const dim3 blocks(N, C_out);

    conv_min_add_multiply_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, S, P,
        constant_value,
        scaling_factor);

    return output;
}
"""

conv_min_add_multiply = load_inline(
    name="conv_min_add_multiply",
    cpp_sources=conv_min_add_multiply_cpp_source,
    functions=["conv_min_add_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor
        self.conv_min_add_multiply = conv_min_add_multiply

    def forward(self, x):
        return self.conv_min_add_multiply.conv_min_add_multiply_hip(
            x,
            self.conv.weight,
            self.bias,
            self.conv.kernel_size[0],
            self.conv.stride[0],
            self.conv.padding[0],
            self.constant_value,
            self.scaling_factor
        )