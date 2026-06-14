import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_mish_add_hardtanh_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf, fmaxf, fminf

// Mish activation function: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x))
__device__ float mish_activation(float x) {
    return x * tanhf(logf(1.0f + expf(x)));
}

// Hardtanh activation function: clamp(x, min_val, max_val)
__device__ float hardtanh_activation(float x, float min_val, float max_val) {
    return fmaxf(min_val, fminf(x, max_val));
}

__global__ void conv_transpose_mish_add_hardtanh_scale_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int K, int S, int P, int OP,
    float add_value, float scale) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        float sum = 0.0f;
        int H_out_idx = threadIdx.x;
        int W_out_idx = threadIdx.y;

        if (H_out_idx < H_out && W_out_idx < W_out) {
            // Calculate input indices for transposed convolution
            int H_in_start = H_out_idx * S - OP;
            int W_in_start = W_out_idx * S - OP;

            for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_in_idx = H_in_start + k_h;
                        int w_in_idx = W_in_start + k_w;

                        if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                            int input_idx = n_idx * C_in * H_in * W_in +
                                            c_in_idx * H_in * W_in +
                                            h_in_idx * W_in + w_in_idx;
                            int weight_idx = c_idx * C_in * K * K +
                                             c_in_idx * K * K +
                                             k_h * K + k_w;
                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
            }

            if (bias != nullptr) {
                sum += bias[c_idx];
            }

            // Apply Mish activation
            sum = mish_activation(sum);
            // Add constant value
            sum = sum + add_value;
            // Apply Hardtanh activation
            sum = hardtanh_activation(sum, -1.0f, 1.0f);
            // Scale the output
            sum = sum * scale;

            int output_idx = n_idx * C_out * H_out * W_out +
                             c_idx * H_out * W_out +
                             H_out_idx * W_out + W_out_idx;
            output[output_idx] = sum;
        }
    }
}

torch::Tensor conv_transpose_mish_add_hardtanh_scale_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int K, int S, int P, int OP,
    float add_value, float scale) {

    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Threads per block in X dimension
    const int block_size_y = 16; // Threads per block in Y dimension
    const dim3 threads(block_size_x, block_size_y);
    const dim3 blocks(N, C_out);

    conv_transpose_mish_add_hardtanh_scale_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        K, S, P, OP,
        add_value, scale
    );

    return output;
}
"""

conv_transpose_mish_add_hardtanh_scale = load_inline(
    name="conv_transpose_mish_add_hardtanh_scale",
    cpp_sources=conv_transpose_mish_add_hardtanh_scale_cpp_source,
    functions=["conv_transpose_mish_add_hardtanh_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale
        self.conv_transpose_mish_add_hardtanh_scale = conv_transpose_mish_add_hardtanh_scale

    def forward(self, x):
        # Extract parameters from the transposed convolution layer
        weight = self.conv_transpose.weight
        bias = self.conv_transpose.bias
        N, C_in, H_in, W_in = x.size()
        C_out = self.conv_transpose.out_channels
        H_out = self.conv_transpose._output_padding((H_in, W_in), kernel_size, stride, padding, output_padding)[0]
        W_out = self.conv_transpose._output_padding((H_in, W_in), kernel_size, stride, padding, output_padding)[1]
        K = kernel_size
        S = stride
        P = padding
        OP = output_padding

        return self.conv_transpose_mish_add_hardtanh_scale.conv_transpose_mish_add_hardtanh_scale_hip(
            x, weight, bias,
            N, C_in, H_in, W_in,
            C_out, H_out, W_out,
            K, S, P, OP,
            self.add_value, self.scale
        )