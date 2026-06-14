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
    int K, int stride, int padding) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int c_group = c_idx / C;
        int c_offset = c_idx % C;

        for (int h_out = threadIdx.y; h_out < H_out; h_out += blockDim.y) {
            for (int w_out = threadIdx.x; w_out < W_out; w_out += blockDim.x) {
                float sum = 0.0f;
                int h_start = h_out * stride - padding;
                int w_start = w_out * stride - padding;

                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_in = h_start + k_h;
                        int w_in = w_start + k_w;

                        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            sum += input[n_idx * C * H_in * W_in + c_group * H_in * W_in + h_in * W_in + w_in] *
                                   weight[c_idx * K * K + k_h * K + k_w];
                        }
                    }
                }
                output[n_idx * C * H_out * W_out + c_group * H_out * W_out + h_out * W_out + w_out] = sum;
            }
        }
    }
}

torch::Tensor depthwise_conv2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Get dimensions from the weight tensor
    int K = weight.size(2); // Assuming square kernel

    // Calculate output dimensions
    int H_out = (H_in + 2 * padding - K) / stride + 1;
    int W_out = (W_in + 2 * padding - K) / stride + 1;

    // Create output tensor
    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 16; // Threads per block in X dimension
    const int block_size_y = 16; // Threads per block in Y dimension
    dim3 threads(block_size_x, block_size_y);
    dim3 blocks(N, C);

    // Launch the HIP kernel
    hipLaunchKernelGGL(depthwise_conv2d_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C, H_in, W_in, H_out, W_out, K, stride, padding);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=(kernel_size, kernel_size), stride=stride, padding=padding, groups=in_channels, bias=bias)
        self.depthwise_conv2d = depthwise_conv2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.conv2d.weight
        stride = self.conv2d.stride[0] # Assuming square stride
        padding = self.conv2d.padding[0] # Assuming square padding

        return self.depthwise_conv2d.depthwise_conv2d_hip(x, weight, stride, padding)