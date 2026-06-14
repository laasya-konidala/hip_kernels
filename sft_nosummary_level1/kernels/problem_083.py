import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

depthwise_conv2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int c_group = c_idx / C; // For depthwise, each group is 1 channel

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                int h_in_start = h_out * stride - padding;
                int w_in_start = w_out * stride - padding;

                for (int k_h = 0; k_h < kernel_size; ++k_h) {
                    for (int k_w = 0; k_w < kernel_size; ++k_w) {
                        int h_in = h_in_start + k_h * dilation;
                        int w_in = w_in_start + k_w * dilation;

                        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            int input_idx = n_idx * C * H_in * W_in +
                                            c_idx * H_in * W_in +
                                            h_in * W_in + w_in;
                            int weight_idx = c_group * kernel_size * kernel_size +
                                             k_h * kernel_size + k_w;
                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
                int output_idx = n_idx * C * H_out * W_out +
                                 c_idx * H_out * W_out +
                                 h_out * W_out + w_out;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor depthwise_conv2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Get kernel dimensions
    int kernel_size = weight.size(2); // Assuming square kernel (K, K)
    int out_channels = weight.size(0);

    // Calculate output dimensions
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Create output tensor
    auto output = torch::zeros({N, out_channels, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 32;
    const int block_size_y = 32;
    dim3 block_dim(block_size_x, block_size_y);
    dim3 grid_dim((N + block_size_x - 1) / block_size_x, (out_channels + block_size_y - 1) / block_size_y);

    // Launch the HIP kernel
    hipLaunchKernelGGL(depthwise_conv2d_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory size (not used in this kernel)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C, H_in, W_in,
                       H_out, W_out,
                       kernel_size, stride, padding, dilation);

    return output;
}
"""

depthwise_conv2d = load_inline(
    name="depthwise_conv2d",
    cpp_sources=depthwise_conv2d_cpp_source,
    functions=["depthwise_conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, in_channels, kernel_size=(kernel_size, 1), stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        
        # Store the custom HIP function
        self.depthwise_conv2d_hip = depthwise_conv2d.depthwise_conv2d_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract parameters from the original conv2d layer
        weight = self.conv2d.weight
        stride = self.conv2d.stride[0]
        padding = self.conv2d.padding[0]
        dilation = self.conv2d.dilation[0]

        # Call the custom HIP function
        return self.depthwise_conv2d_hip(x, weight, stride, padding, dilation)