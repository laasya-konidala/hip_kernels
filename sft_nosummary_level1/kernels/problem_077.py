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
    int C_out, int K_d, int K_h, int K_w,
    int D_out, int H_out, int W_out,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        for (int d_out_idx = threadIdx.x; d_out_idx < D_out; d_out_idx += blockDim.x) {
            for (int h_out_idx = 0; h_out_idx < H_out; ++h_out_idx) {
                for (int w_out_idx = 0; w_out_idx < W_out; ++w_out_idx) {
                    float sum = 0.0f;
                    for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                        for (int k_d_idx = 0; k_d_idx < K_d; ++k_d_idx) {
                            for (int k_h_idx = 0; k_h_idx < K_h; ++k_h_idx) {
                                for (int k_w_idx = 0; k_w_idx < K_w; ++k_w_idx) {
                                    int d_in_idx = d_out_idx * stride_d - padding_d + k_d_idx * dilation_d;
                                    int h_in_idx = h_out_idx * stride_h - padding_h + k_h_idx * dilation_h;
                                    int w_in_idx = w_out_idx * stride_w - padding_w + k_w_idx * dilation_w;

                                    if (d_in_idx >= 0 && d_in_idx < D_in &&
                                        h_in_idx >= 0 && h_in_idx < H_in &&
                                        w_in_idx >= 0 && w_in_idx < W_in) {
                                        int input_flat_idx = n_idx * C_in * D_in * H_in * W_in +
                                                            c_in_idx * D_in * H_in * W_in +
                                                            d_in_idx * H_in * W_in +
                                                            h_in_idx * W_in +
                                                            w_in_idx;

                                        int weight_flat_idx = c_out_idx * C_in * K_d * K_h * K_w +
                                                             c_in_idx * K_d * K_h * K_w +
                                                             k_d_idx * K_h * K_w +
                                                             k_h_idx * K_w +
                                                             k_w_idx;

                                        sum += input[input_flat_idx] * weight[weight_flat_idx];
                                    }
                                }
                            }
                        }
                    }
                    int output_flat_idx = n_idx * C_out * D_out * H_out * W_out +
                                           c_out_idx * D_out * H_out * W_out +
                                           d_out_idx * H_out * W_out +
                                           h_out_idx * W_out +
                                           w_out_idx;
                    output[output_flat_idx] = sum;
                }
            }
        }
    }
}

torch::Tensor conv_transpose3d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w) {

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
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    // Calculate output dimensions based on PyTorch's ConvTranspose3d formula
    int D_out = (D_in - 1) * stride_d - 2 * padding_d + (dilation_d * (K_d - 1)) + 1;
    int H_out = (H_in - 1) * stride_h - 2 * padding_h + (dilation_h * (K_h - 1)) + 1;
    int W_out = (W_in - 1) * stride_w - 2 * padding_w + (dilation_w * (K_w - 1)) + 1;

    // Create output tensor
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define grid and block dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    dim3 grid(D_out, C_out);
    dim3 block(block_size);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_transpose3d_kernel,
                       grid,
                       block,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0); // stream (0 for default stream)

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d_op = conv_transpose3d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the main convolution transpose operation
        output = self.conv_transpose3d_op.conv_transpose3d_hip(
            x,
            self.weight,
            self.stride, self.stride, self.stride,
            self.padding, self.padding, self.padding,
            self.dilation, self.dilation, self.dilation
        )

        # If bias is present, add it to the output
        if self.bias is not None:
            # PyTorch's ConvTranspose3d adds bias per output channel, which is equivalent to broadcasting along spatial dimensions
            output = output + self.bias.view(1, -1, 1, 1, 1)

        return output