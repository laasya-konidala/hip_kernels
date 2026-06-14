import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_add_min_gelu_multiply_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, fminf

// GELU approximation using erf
__device__ float gelu_approx(float x) {
    return 0.5f * x * (1.0f + erff(x / sqrtf(2.0f)));
}

__global__ void conv_transpose_add_min_gelu_multiply_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int K, int S, float add_value, float multiply_value) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        float sum = 0.0f;
        for (int c_k = 0; c_k < C_in; ++c_k) {
            for (int h_k = 0; h_k < K; ++h_k) {
                for (int w_k = 0; w_k < K; ++w_k) {
                    int h_in = n_idx * S * H_out + h_k;
                    int w_in = c_idx * S * W_out + w_k;

                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        int input_idx = n_idx * C_in * H_in * W_in +
                                         c_k * H_in * W_in +
                                         h_in * W_in +
                                         w_in;
                        int weight_idx = c_idx * C_in * K * K +
                                         c_k * K * K +
                                         h_k * K +
                                         w_k;
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }

        if (bias != nullptr) {
            sum += bias[c_idx];
        }

        sum += add_value;
        sum = fminf(sum, 0.0f);
        sum = gelu_approx(sum);
        sum *= multiply_value;

        int output_idx = n_idx * C_out * H_out * W_out +
                         c_idx * H_out * W_out +
                         0 * W_out + // Assuming H_out and W_out are 1 for simplicity
                         0;
        output[output_idx] = sum;
    }
}

torch::Tensor conv_transpose_add_min_gelu_multiply_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int K, int S, float add_value, float multiply_value) {

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 256;
    const int block_size_y = 1;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x, block_size_y);

    conv_transpose_add_min_gelu_multiply_kernel<<<grid, block>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.defined() ? bias.data_ptr<float>() : nullptr, output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        K, S, add_value, multiply_value
    );

    return output;
}
"""

conv_transpose_add_min_gelu_multiply = load_inline(
    name="conv_transpose_add_min_gelu_multiply",
    cpp_sources=conv_transpose_add_min_gelu_multiply_cpp_source,
    functions=["conv_transpose_add_min_gelu_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value
        self.conv_transpose_add_min_gelu_multiply = conv_transpose_add_min_gelu_multiply

    def forward(self, x):
        # Extract parameters for the custom kernel
        N, C_in, H_in, W_in = x.size()
        C_out = self.conv_transpose.out_channels
        H_out, W_out = self.conv_transpose._output_padding(x, None, self.conv_transpose.stride, self.conv_transpose.padding, self.conv_transpose.dilation, self.conv_transpose.kernel_size)
        K = self.conv_transpose.kernel_size[0]
        S = self.conv_transpose.stride[0]

        # Call the custom HIP kernel
        return self.conv_transpose_add_min_gelu_multiply.conv_transpose_add_min_gelu_multiply_hip(
            x, self.conv_transpose.weight, self.conv_transpose.bias,
            N, C_in, H_in, W_in,
            C_out, H_out, W_out,
            K, S, self.add_value, self.multiply_value
        )