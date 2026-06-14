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
    int C_out, int K, int S, int P, int D) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        for (int h_out_idx = threadIdx.x; h_out_idx < H_in * S; h_out_idx += blockDim.x) {
            for (int w_out_idx = 0; w_out_idx < W_in * S; ++w_out_idx) {
                float sum = 0.0f;
                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in_idx = h_out_idx - k_h * D;
                            int w_in_idx = w_out_idx - k_w * D;

                            if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                                int input_flat_idx = n_idx * C_in * H_in * W_in +
                                                     c_in_idx * H_in * W_in +
                                                     h_in_idx * W_in + w_in_idx;
                                int weight_flat_idx = c_out_idx * C_in * K * K +
                                                      c_in_idx * K * K +
                                                      k_h * K + k_w;
                                sum += input[input_flat_idx] * weight[weight_flat_idx];
                            }
                        }
                    }
                }
                int output_flat_idx = n_idx * C_out * H_in * S * W_in * S +
                                       c_out_idx * H_in * S * W_in * S +
                                       h_out_idx * W_in * S + w_out_idx;
                atomicAdd(&output[output_flat_idx], sum);
            }
        }
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation) {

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
    int H_out = (H_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;
    int W_out = (W_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;

    // Create output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define grid and block dimensions for kernel launch
    const int block_size_x = 256; // A common block size for 1D parallelism
    const int num_blocks_x = H_in * S;
    const int num_blocks_y = C_out;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x);

    // Launch the HIP kernel
    conv_transpose2d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, S, P, D);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose2d_op = conv_transpose2d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the transposed convolution operation
        output = self.conv_transpose2d_op.conv_transpose2d_hip(x, self.weight, self.stride, self.padding, self.dilation)
        
        # Add bias if it exists
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1)
        
        return output