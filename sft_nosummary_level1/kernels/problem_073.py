import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <vector>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int K, int S, int P, int G, int D_out, int H_out, int W_out) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int g_idx = c_out_idx / (C_out / G);
        int c_in_idx_start = g_idx * (C_in / G);
        int c_in_idx_end = c_in_idx_start + (C_in / G);

        for (int d_out_idx = threadIdx.x; d_out_idx < D_out; d_out_idx += blockDim.x) {
            for (int h_out_idx = 0; h_out_idx < H_out; ++h_out_idx) {
                for (int w_out_idx = 0; w_out_idx < W_out; ++w_out_idx) {
                    float sum = 0.0f;
                    for (int c_in_idx = c_in_idx_start; c_in_idx < c_in_idx_end; ++c_in_idx) {
                        for (int k_d = 0; k_d < K; ++k_d) {
                            for (int k_h = 0; k_h < K; ++k_h) {
                                for (int k_w = 0; k_w < K; ++k_w) {
                                    int d_in_idx = d_out_idx * S - P - k_d;
                                    int h_in_idx = h_out_idx * S - P - k_h;
                                    int w_in_idx = w_out_idx * S - P - k_w;

                                    if (d_in_idx >= 0 && d_in_idx < D_in &&
                                        h_in_idx >= 0 && h_in_idx < H_in &&
                                        w_in_idx >= 0 && w_in_idx < W_in) {
                                        int input_linear_idx = n_idx * (C_in * D_in * H_in * W_in) +
                                                              c_in_idx * (D_in * H_in * W_in) +
                                                              d_in_idx * (H_in * W_in) +
                                                              h_in_idx * W_in + w_in_idx;

                                        int weight_linear_idx = c_out_idx * (C_in / G * K * K * K) +
                                                               c_in_idx * (K * K * K) +
                                                               k_d * (K * K) + k_h * K + k_w;

                                        sum += input[input_linear_idx] * weight[weight_linear_idx];
                                    }
                                }
                            }
                        }
                    }
                    int output_linear_idx = n_idx * (C_out * D_out * H_out * W_out) +
                                             c_out_idx * (D_out * H_out * W_out) +
                                             d_out_idx * (H_out * W_out) +
                                             h_out_idx * W_out + w_out_idx;
                    output[output_linear_idx] = sum;
                }
            }
        }
    }
}

torch::Tensor conv_transpose3d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel (K, K, K)

    // Calculate output dimensions based on PyTorch's ConvTranspose3d formula
    int D_out = (D_in - 1) * stride + K - 2 * padding;
    int H_out = (H_in - 1) * stride + K - 2 * padding;
    int W_out = (W_in - 1) * stride + K - 2 * padding;

    // Create output tensor
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define kernel launch parameters
    const int block_size = 256;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_transpose3d_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size),
                       0, // shared memory size
                       0, // stream
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, K, stride, padding, groups, D_out, H_out, W_out);

    return output;
}
"""

conv_transpose3d = load_inline(
    name="conv_transpose3d",
    cpp_sources=conv_transpose3d_cpp_source,
    functions=["conv_transpose3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d_weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size, kernel_size))
        if bias:
            self.conv_transpose3d_bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.conv_transpose3d_bias = None
        self.stride = stride
        self.padding = padding
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = conv_transpose3d.conv_transpose3d_hip(x, self.conv_transpose3d_weight, self.stride, self.padding, self.groups)
        if self.conv_transpose3d_bias is not None:
            output = output + self.conv_transpose3d_bias.view(1, -1, 1, 1, 1)
        return output