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
#include <cmath> // For floorf

// Helper function to calculate output dimensions
void calculate_output_dims(int N, int C_in, int H_in, int W_in,
                           int C_out, int K_h, int K_w, int S_h, int S_w,
                           int P_h, int P_w, int D_h, int D_w,
                           int G,
                           int& H_out, int& W_out) {
    H_out = static_cast<int>(std::floor(static_cast<float>(H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h)) + 1;
    W_out = static_cast<int>(std::floor(static_cast<float>(W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w)) + 1;
}

__global__ void conv2d_kernel(const float* input, const float* weight, float* output,
                             int N, int C_in, int H_in, int W_in,
                             int C_out, int K_h, int K_w, int S_h, int S_w,
                             int P_h, int P_w, int D_h, int D_w,
                             int G) {
    int n_idx = blockIdx.x;
    int total_outputs = N * C_out;

    if (n_idx < total_outputs) {
        int n = n_idx / C_out;
        int c_out = n_idx % C_out;

        int g = c_out / (C_out / G);
        int c_in_start = g * (C_in / G);
        int c_in_end = c_in_start + (C_in / G) - 1;

        int H_out, W_out;
        calculate_output_dims(N, C_in, H_in, W_in, C_out, K_h, K_w, S_h, S_w, P_h, P_w, D_h, D_w, G, H_out, W_out);

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                for (int c_in = c_in_start; c_in <= c_in_end; ++c_in) {
                    int weight_idx_base = c_out * (C_in / G) * K_h * K_w + (c_in - c_in_start) * K_h * K_w;
                    for (int k_h = 0; k_h < K_h; ++k_h) {
                        for (int k_w = 0; k_w < K_w; ++k_w) {
                            int h_in = h_out * S_h - P_h + k_h * D_h;
                            int w_in = w_out * S_w - P_w + k_w * D_w;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                                int weight_idx = weight_idx_base + k_h * K_w + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                int output_idx = n * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv2d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride_h, int stride_w,
                         int padding_h, int padding_w,
                         int dilation_h, int dilation_w,
                         int groups) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Get weight dimensions
    int C_out = weight.size(0);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Calculate output dimensions
    int H_out, W_out;
    calculate_output_dims(N, C_in, H_in, W_in, C_out, K_h, K_w, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w, groups, H_out, W_out);

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Launch the HIP kernel
    int total_outputs = N * C_out;
    const int block_size = 256;
    const int num_blocks = (total_outputs + block_size - 1) / block_size;

    conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w, stride_h, stride_w, padding_h, padding_w, dilation_h, dilation_w,
        groups
    );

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d_op = conv2d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size[0], kernel_size[1]))
        self.bias = nn.Parameter(torch.randn(out_channels)) if bias else None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the convolution operation
        output = self.conv2d_op.conv2d_hip(x, self.weight, self.stride[0], self.stride[1], self.padding[0], self.padding[1], self.dilation[0], self.dilation[1], self.groups)
        
        # Add bias if it exists
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1)
        
        return output