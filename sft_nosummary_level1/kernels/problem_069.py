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
#include <cmath> // For floorf

// Helper function to calculate output dimensions
void calculate_output_dims(int N, int C_in, int H_in, int W_in,
                           int C_out, int K_h, int K_w, int S_h, int S_w,
                           int P_h, int P_w, int O_p_h, int O_p_w, int D_h, int D_w,
                           int G,
                           int& N_out, int& C_out_out, int& H_out, int& W_out) {
    N_out = N;
    C_out_out = C_out;
    H_out = S_h * (H_in - 1) + D_h * (K_h - 1) + O_p_h - 2 * P_h;
    W_out = S_w * (W_in - 1) + D_w * (K_w - 1) + O_p_w - 2 * P_w;
}

__global__ void conv_transpose2d_kernel(const float* input, const float* weight, float* output,
                                       int N, int C_in, int H_in, int W_in,
                                       int C_out, int K_h, int K_w, int S_h, int S_w,
                                       int P_h, int P_w, int O_p_h, int O_p_w, int D_h, int D_w,
                                       int G) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        int group_idx = c_idx / (C_out / G);
        int local_c_in_start = group_idx * (C_in / G);
        int local_c_out_start = group_idx * (C_out / G);

        for (int h_out = threadIdx.y; h_out < H_out; h_out += blockDim.y) {
            for (int w_out = threadIdx.x; w_out < W_out; w_out += blockDim.x) {
                float sum = 0.0f;
                for (int kh = 0; kh < K_h; ++kh) {
                    for (int kw = 0; kw < K_w; ++kw) {
                        int h_in = (h_out - O_p_h + kh * D_h) / S_h;
                        int w_in = (w_out - O_p_w + kw * D_w) / S_w;

                        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            for (int c_in = 0; c_in < (C_in / G); ++c_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                (local_c_in_start + c_in) * H_in * W_in +
                                                h_in * W_in + w_in;
                                int weight_idx = c_idx * (C_in / G) * K_h * K_w +
                                                 c_in * K_h * K_w +
                                                 kh * K_w + kw;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                int output_idx = n_idx * C_out * H_out * W_out +
                                  c_idx * H_out * W_out +
                                  h_out * W_out + w_out;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv_transpose2d_hip(torch::Tensor input, torch::Tensor weight,
                                   int stride_h, int stride_w,
                                   int padding_h, int padding_w,
                                   int output_padding_h, int output_padding_w,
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
    int N_out, C_out_out, H_out, W_out;
    calculate_output_dims(N, C_in, H_in, W_in,
                         C_out, K_h, K_w, stride_h, stride_w,
                         padding_h, padding_w, output_padding_h, output_padding_w,
                         dilation_h, dilation_w,
                         groups,
                         N_out, C_out_out, H_out, W_out);

    // Create output tensor
    auto output = torch::zeros({N_out, C_out_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 32; // Threads per block in X dimension
    const int block_size_y = 32; // Threads per block in Y dimension
    dim3 threads(block_size_x, block_size_y);
    dim3 blocks(N, C_out);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_transpose2d_kernel,
                       input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
                       N, C_in, H_in, W_in,
                       C_out, K_h, K_w, stride_h, stride_w,
                       padding_h, padding_w, output_padding_h, output_padding_w,
                       dilation_h, dilation_w,
                       groups,
                       threads, blocks, 0, 0);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose2d_op = conv_transpose2d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size[0], kernel_size[1]))
        self.bias = None
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        output = self.conv_transpose2d_op.conv_transpose2d_hip(x, self.weight,
                                                             self.stride[0], self.stride[1],
                                                             self.padding[0], self.padding[1],
                                                             self.output_padding[0], self.output_padding[1],
                                                             self.dilation[0], self.dilation[1],
                                                             self.groups)
        
        # Add bias if present
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1).expand_as(output)
        
        return output