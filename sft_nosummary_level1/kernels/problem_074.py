import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_1d_dilated_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void conv_transpose_1d_dilated_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int L_in,
    int C_out, int K, int L_out,
    int stride, int padding, int dilation) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int output_length = L_out;
        int input_length = L_in;
        int kernel_length = K;

        for (int l_out_idx = threadIdx.x; l_out_idx < output_length; l_out_idx += blockDim.x) {
            float sum = 0.0f;
            for (int k_idx = 0; k_idx < kernel_length; ++k_idx) {
                int l_in_idx = (l_out_idx - k_idx * dilation + padding * stride) / stride;

                if (l_in_idx >= 0 && l_in_idx < input_length) {
                    for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                        int input_flat_idx = n_idx * C_in * input_length + c_in_idx * input_length + l_in_idx;
                        int weight_flat_idx = c_out_idx * C_in * kernel_length + c_in_idx * kernel_length + k_idx;
                        sum += input[input_flat_idx] * weight[weight_flat_idx];
                    }
                }
            }
            int output_flat_idx = n_idx * C_out * output_length + c_out_idx * output_length + l_out_idx;
            output[output_flat_idx] = sum;
        }
    }
}

torch::Tensor conv_transpose_1d_dilated_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size for ConvTranspose1d is typically (1, 1, K)

    // Calculate output length using the formula for transposed convolution
    // L_out = (L_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1
    int L_out = (L_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;

    // Create the output tensor on the same device as input
    auto output = torch::zeros({N, C_out, L_out}, input.options());

    const int block_size = 256;
    const int num_blocks_x = (L_out + block_size - 1) / block_size;
    const int num_blocks_y = C_out;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size);

    conv_transpose_1d_dilated_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, L_in,
        C_out, K, L_out,
        stride, padding, dilation);

    return output;
}
"""

conv_transpose_1d_dilated = load_inline(
    name="conv_transpose_1d_dilated",
    cpp_sources=conv_transpose_1d_dilated_cpp_source,
    functions=["conv_transpose_1d_dilated_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        self.conv_transpose_1d_dilated = conv_transpose_1d_dilated

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.conv1d_transpose.dilation != 1:
            weight = self.conv1d_transpose.weight
            stride = self.conv1d_transpose.stride[0]
            padding = self.conv1d_transpose.padding[0]
            dilation = self.conv1d_transpose.dilation[0]
            return self.conv_transpose_1d_dilated.conv_transpose_1d_dilated_hip(x, weight, stride, padding, dilation)
        else:
            return self.conv1d_transpose(x)