import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

depthwise_separable_conv_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void depthwise_conv_kernel(const float* input, const float* filter, float* output,
                                      int N, int C_in, int H_in, int W_in,
                                      int C_out, int H_out, int W_out,
                                      int kernel_size, int stride, int padding, int dilation) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_in) {
        int h_start = threadIdx.x;
        int w_start = threadIdx.y;

        int total_h_blocks = (H_out + blockDim.x - 1) / blockDim.x;
        int total_w_blocks = (W_out + blockDim.y - 1) / blockDim.y;

        for (int h_block = h_start; h_block < total_h_blocks; h_block += blockDim.x) {
            for (int w_block = w_start; w_block < total_w_blocks; w_block += blockDim.y) {
                int h_out = h_block;
                int w_out = w_block;

                if (h_out < H_out && w_out < W_out) {
                    float sum = 0.0f;
                    int h_in = h_out * stride - padding;
                    int w_in = w_out * stride - padding;

                    for (int kh = 0; kh < kernel_size; ++kh) {
                        for (int kw = 0; kw < kernel_size; ++kw) {
                            int current_h_in = h_in + kh * dilation;
                            int current_w_in = w_in + kw * dilation;

                            if (current_h_in >= 0 && current_h_in < H_in &&
                                current_w_in >= 0 && current_w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_idx * H_in * W_in +
                                                current_h_in * W_in +
                                                current_w_in;
                                int filter_idx = c_idx * kernel_size * kernel_size +
                                                 kh * kernel_size + kw;
                                sum += input[input_idx] * filter[filter_idx];
                            }
                        }
                    }
                    int output_idx = n_idx * C_out * H_out * W_out +
                                     c_idx * H_out * W_out +
                                     h_out * W_out +
                                     w_out;
                    output[output_idx] = sum;
                }
            }
        }
    }
}

__global__ void pointwise_conv_kernel(const float* input, const float* filter, float* output,
                                      int N, int C_in, int H_in, int W_in,
                                      int C_out, int H_out, int W_out) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int h_start = threadIdx.x;
        int w_start = threadIdx.y;

        int total_h_blocks = (H_out + blockDim.x - 1) / blockDim.x;
        int total_w_blocks = (W_out + blockDim.y - 1) / blockDim.y;

        for (int h_block = h_start; h_block < total_h_blocks; h_block += blockDim.x) {
            for (int w_block = w_start; w_block < total_w_blocks; w_block += blockDim.y) {
                int h_out = h_block;
                int w_out = w_block;

                if (h_out < H_out && w_out < W_out) {
                    float sum = 0.0f;
                    for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                        int input_idx = n_idx * C_in * H_in * W_in +
                                         c_in_idx * H_in * W_in +
                                         h_out * W_in +
                                         w_out;
                        int filter_idx = c_out_idx * C_in + c_in_idx;
                        sum += input[input_idx] * filter[filter_idx];
                    }
                    int output_idx = n_idx * C_out * H_out * W_out +
                                     c_out_idx * H_out * W_out +
                                     h_out * W_out +
                                     w_out;
                    output[output_idx] = sum;
                }
            }
        }
    }
}

torch::Tensor depthwise_separable_conv_hip(torch::Tensor input, torch::Tensor depthwise_filter, torch::Tensor pointwise_filter,
                                           int stride, int padding, int dilation) {
    // Ensure input is on CUDA device
    input = input.to(torch::kCUDA);
    depthwise_filter = depthwise_filter.to(torch::kCUDA);
    pointwise_filter = pointwise_filter.to(torch::kCUDA);

    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Get depthwise filter dimensions
    int kernel_size = depthwise_filter.size(2); // Assuming square kernel

    // Calculate output dimensions for depthwise conv
    int H_out_depthwise = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out_depthwise = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Create output tensor for depthwise conv
    auto depthwise_output = torch::empty({N, C_in, H_out_depthwise, W_out_depthwise}, input.options());

    // Launch depthwise convolution kernel
    const int block_size_x = 8;
    const int block_size_y = 8;
    dim3 grid_depthwise(N, C_in);
    dim3 block_depthwise(block_size_x, block_size_y);
    hipLaunchKernelGGL(depthwise_conv_kernel,
                       grid_depthwise,
                       block_depthwise,
                       0,
                       0,
                       input.data_ptr<float>(),
                       depthwise_filter.data_ptr<float>(),
                       depthwise_output.data_ptr<float>(),
                       N, C_in, H_in, W_in,
                       C_in, H_out_depthwise, W_out_depthwise,
                       kernel_size, stride, padding, dilation);

    // Get pointwise filter dimensions
    int C_out = pointwise_filter.size(0);

    // Output dimensions for pointwise conv are the same as depthwise conv output dimensions
    H_out_depthwise = depthwise_output.size(2);
    W_out_depthwise = depthwise_output.size(3);

    // Create output tensor for pointwise conv
    auto final_output = torch::empty({N, C_out, H_out_depthwise, W_out_depthwise}, input.options());

    // Launch pointwise convolution kernel
    dim3 grid_pointwise(N, C_out);
    hipLaunchKernelGGL(pointwise_conv_kernel,
                       grid_pointwise,
                       block_depthwise,
                       0,
                       0,
                       depthwise_output.data_ptr<float>(),
                       pointwise_filter.data_ptr<float>(),
                       final_output.data_ptr<float>(),
                       N, C_in, H_out_depthwise, W_out_depthwise,
                       C_out, H_out_depthwise, W_out_depthwise);

    return final_output;
}
"""

depthwise_separable_conv = load_inline(
    name="depthwise_separable_conv",
    cpp_sources=depthwise_separable_conv_cpp_source,
    functions=["depthwise_separable_conv_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
        
        # Store the custom HIP function
        self.depthwise_separable_conv_hip = depthwise_separable_conv.depthwise_separable_conv_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract weights from nn.Conv2d layers
        depthwise_filter = self.depthwise.weight
        pointwise_filter = self.pointwise.weight

        # Call the custom HIP function
        return self.depthwise_separable_conv_hip(x, depthwise_filter, pointwise_filter, self.depthwise.stride[0], self.depthwise.padding[0], self.depthwise.dilation[0])