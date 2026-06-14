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
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P, int OP,
    int G) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int g_idx = c_out_idx / (C_out / G);
        int c_in_start = g_idx * (C_in / G);
        int c_in_end = c_in_start + (C_in / G);

        for (int c_in_idx = c_in_start; c_in_idx < c_in_end; ++c_in_idx) {
            for (int h_out_idx = 0; h_out_idx < H_in * S - P + OP; ++h_out_idx) {
                for (int w_out_idx = 0; w_out_idx < W_in * S - P + OP; ++w_out_idx) {
                    float sum = 0.0f;
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in_idx = h_out_idx - k_h * S + P;
                            int w_in_idx = w_out_idx - k_w * S + P;

                            if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                                int input_linear_idx = n_idx * C_in * H_in * W_in +
                                                      c_in_idx * H_in * W_in +
                                                      h_in_idx * W_in + w_in_idx;
                                int weight_linear_idx = c_out_idx * C_in * K * K +
                                                       c_in_idx * K * K +
                                                       k_h * K + k_w;
                                sum += input[input_linear_idx] * weight[weight_linear_idx];
                            }
                        }
                    }
                    int output_linear_idx = n_idx * C_out * (H_in * S - P + OP) * (W_in * S - P + OP) +
                                             c_out_idx * (H_in * S - P + OP) * (W_in * S - P + OP) +
                                             h_out_idx * (W_in * S - P + OP) + w_out_idx;
                    atomicAdd(&output[output_linear_idx], sum);
                }
            }
        }
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel

    // Calculate output dimensions based on PyTorch's ConvTranspose2d formula
    int H_out = H_in * stride - padding + output_padding;
    int W_out = W_in * stride - padding + output_padding;

    // Create output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 256; // Example block size, adjust for optimal performance
    const int block_size_y = 1;   // Process one output channel per thread block

    dim3 blocks(H_out * W_out, C_out);
    dim3 threads(block_size_x, block_size_y);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_transpose2d_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, H_in, W_in,
                       C_out, K, stride, padding, output_padding,
                       groups);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose2d_op = conv_transpose2d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the main operation
        output = self.conv_transpose2d_op.conv_transpose2d_hip(
            x,
            self.weight,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups
        )

        # Add bias if present
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1).expand_as(output)

        return output