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
#include <cmath>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output,
                              int N, int C_in, int H_in, int W_in,
                              int C_out, int K, int S, int P, int D) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int h_out_start = n_idx * C_out * H_in * W_in + c_out_idx * H_in * W_in;
        for (int h_out_idx = 0; h_out_idx < H_in; ++h_out_idx) {
            int w_out_start = h_out_start + h_out_idx * W_in;
            for (int w_out_idx = 0; w_out_idx < W_in; ++w_out_idx) {
                float sum = 0.0f;
                int h_in_start = h_out_idx * S - P;
                int w_in_start = w_out_idx * S - P;

                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_in_idx = h_in_start + k_h * D;
                        int w_in_idx = w_in_start + k_w * D;

                        if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                            int input_idx = n_idx * C_in * H_in * W_in + (c_out_idx % C_in) * H_in * W_in + h_in_idx * W_in + w_in_idx;
                            int weight_idx = c_out_idx * C_in * K * K + (c_out_idx % C_in) * K * K + k_h * K + k_w;
                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
                output[w_out_start + w_out_idx] = sum;
            }
        }
    }
}

torch::Tensor conv2d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride, int padding, int dilation) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel (K, K)

    // Calculate output dimensions based on PyTorch's conv2d formula
    int H_out = (H_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

    // Create output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define kernel launch parameters
    dim3 blocks(N, C_out);
    dim3 threads(1, 1);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv2d_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (not used in this kernel)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, H_in, W_in,
                       C_out, K, stride, padding, dilation);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
        # Store the custom HIP kernel function
        self.custom_conv2d = conv2d.conv2d_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Use the custom HIP kernel for the convolution operation
        return self.custom_conv2d(x, self.conv2d.weight, self.conv2d.stride[0], self.conv2d.padding[0], self.conv2d.dilation[0])