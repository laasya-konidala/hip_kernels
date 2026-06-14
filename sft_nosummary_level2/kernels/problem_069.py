import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_hardswish_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

__global__ void conv_hardswish_relu_kernel(const float* input, const float* weight, float* output,
                                           int N, int C_in, int H_in, int W_in,
                                           int C_out, int K, int stride, int padding) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int H_out = (H_in + 2 * padding - K) / stride + 1;
        int W_out = (W_in + 2 * padding - K) / stride + 1;

        for (int h_out_idx = threadIdx.x; h_out_idx < H_out; h_out_idx += blockDim.x) {
            for (int w_out_idx = threadIdx.y; threadIdx.y < W_out; w_out_idx += blockDim.y) {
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

                // Apply HardSwish: x * torch.clamp(x + 3, 0, 6) / 6
                float hardswish_val = sum * fmaxf(0.0f, fminf(6.0f, sum + 3.0f)) / 6.0f;
                // Apply ReLU: max(0, hardswish_val)
                float relu_val = fmaxf(0.0f, hardswish_val);

                int output_idx = n_idx * C_out * H_out * W_out +
                                  c_out_idx * H_out * W_out +
                                  h_out_idx * W_out + w_out_idx;
                output[output_idx] = relu_val;
            }
        }
    }
}

torch::Tensor conv_hardswish_relu_hip(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    auto C_out = weight.size(0);
    auto K = weight.size(2); // Assuming square kernel

    int H_out = (H_in + 2 * padding - K) / stride + 1;
    int W_out = (W_in + 2 * padding - K) / stride + 1;

    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Example block size, adjust for optimal performance
    const int block_size_y = 16; // Example block size, adjust for optimal performance

    dim3 grid(N, C_out);
    dim3 block(block_size_x, block_size_y);

    conv_hardswish_relu_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, stride, padding
    );

    return output;
}
"""

conv_hardswish_relu = load_inline(
    name="conv_hardswish_relu",
    cpp_sources=conv_hardswish_relu_cpp_source,
    functions=["conv_hardswish_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv_hardswish_relu = conv_hardswish_relu

    def forward(self, x):
        x = self.conv(x)
        # The custom kernel now performs both HardSwish and ReLU activation.
        # The original PyTorch code had two separate calls: HardSwish followed by ReLU.
        # The fused kernel is more efficient as it combines these operations.
        return self.conv_hardswish_relu.conv_hardswish_relu_hip(x, self.conv.weight, self.conv.stride[0], self.conv.padding[0])