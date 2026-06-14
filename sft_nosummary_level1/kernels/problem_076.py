import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void conv1d_kernel(const float* input, const float* weight, float* output,
                              int N, int C_in, int L_in, int C_out, int K, int S, int D) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int L_out = (L_in + 2 * 0 - D * (K - 1) - 1) / S + 1; // Calculate L_out based on PyTorch's same padding logic
        for (int l_out_idx = 0; l_out_idx < L_out; ++l_out_idx) {
            float sum = 0.0f;
            for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                for (int k_idx = 0; k_idx < K; ++k_idx) {
                    int l_in_idx = l_out_idx * S + k_idx * D;
                    if (l_in_idx >= 0 && l_in_idx < L_in) {
                        sum += input[n_idx * C_in * L_in + c_in_idx * L_in + l_in_idx] *
                               weight[c_out_idx * C_in * K + c_in_idx * K + k_idx];
                    }
                }
            }
            output[n_idx * C_out * L_out + c_out_idx * L_out + l_out_idx] = sum;
        }
    }
}

torch::Tensor conv1d_hip(torch::Tensor input, torch::Tensor weight, int stride, int dilation) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);
    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size

    // Create the output tensor with the calculated shape
    int L_out = (L_in + 2 * 0 - dilation * (K - 1) - 1) / stride + 1; // Calculate L_out based on PyTorch's same padding logic
    auto output = torch::empty({N, C_out, L_out}, input.options());

    const int block_size_x = 256;
    const int block_size_y = 1;
    const dim3 grid_dim(N, C_out);
    const dim3 block_dim(block_size_x, block_size_y);

    conv1d_kernel<<<grid_dim, block_dim>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, L_in, C_out, K, stride, dilation
    );

    return output;
}
"""

conv1d_op = load_inline(
    name="conv1d_op",
    cpp_sources=conv1d_cpp_source,
    functions=["conv1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv1d_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        if bias:
            self.conv1d_bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.conv1d_bias = None
        self.stride = stride
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = conv1d_op.conv1d_hip(x, self.conv1d_weight, self.stride, self.dilation)
        if self.conv1d_bias is not None:
            output = output + self.conv1d_bias.view(1, -1, 1)
        return output