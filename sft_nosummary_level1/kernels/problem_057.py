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
void calculate_output_dimensions(int N, int C_in, int H_in, int W_in,
                                int C_out, int K, int S, int P, int OP,
                                int G, int& N_out, int& C_out_out, int& H_out_out, int& W_out_out) {
    N_out = N;
    C_out_out = C_out;
    H_out_out = S * (H_in - 1) + K - 2 * P + OP;
    W_out_out = S * (W_in - 1) + K - 2 * P + OP;
}

__global__ void conv_transpose2d_kernel(const float* input, const float* weight, float* output,
                                       int N, int C_in, int H_in, int W_in,
                                       int C_out, int K, int S, int P, int OP, int G) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        int group_idx = c_idx / (C_out / G);
        int local_c_in_start = group_idx * (C_in / G);
        int local_c_out_start = group_idx * (C_out / G);

        for (int h_out = threadIdx.y; h_out < H_out_out; h_out += blockDim.y) {
            for (int w_out = threadIdx.x; w_out < W_out_out; w_out += blockDim.x) {
                float sum = 0.0f;
                for (int c_in = 0; c_in < (C_in / G); ++c_in) {
                    int input_c_idx = local_c_in_start + c_in;
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in = (h_out - k_h + 2 * P) / S;
                            int w_in = (w_out - k_w + 2 * P) / S;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in &&
                                (h_out - k_h + 2 * P) % S == 0 && (w_out - k_w + 2 * P) % S == 0) {
                                int input_idx = n_idx * (C_in * H_in * W_in) +
                                                input_c_idx * (H_in * W_in) +
                                                h_in * W_in + w_in;
                                int weight_idx = c_idx * (K * K * (C_in / G)) +
                                                 c_in * (K * K) +
                                                 k_h * K + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                int output_idx = n_idx * (C_out * H_out_out * W_out_out) +
                                 c_idx * (H_out_out * W_out_out) +
                                 h_out * W_out_out + w_out;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv_transpose2d_hip(torch::Tensor input, torch::Tensor weight,
                                   int stride, int padding, int output_padding, int groups) {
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
    int K = weight.size(2); // Assuming square kernel

    // Calculate output dimensions
    int N_out, C_out_out, H_out_out, W_out_out;
    calculate_output_dimensions(N, C_in, H_in, W_in, C_out, K, stride, padding, output_padding, groups,
                              N_out, C_out_out, H_out_out, W_out_out);

    // Create output tensor
    auto output = torch::zeros({N_out, C_out_out, H_out_out, W_out_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int TILE_X = 16;
    const int TILE_Y = 16;
    dim3 threads(TILE_X, TILE_Y);
    dim3 blocks(W_out_out / TILE_X + (W_out_out % TILE_X != 0),
                H_out_out / TILE_Y + (H_out_out % TILE_Y != 0));

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_transpose2d_kernel,
                       input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
                       N, C_in, H_in, W_in, C_out, K, stride, padding, output_padding, groups);
    hipDeviceSynchronize(); // Synchronize to catch potential errors from kernel launch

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose2d_op = conv_transpose2d
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias

        # Initialize weights and move to GPU
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size))
        if self.bias:
            self.bias_param = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias_param = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the main convolution operation
        output = self.conv_transpose2d_op.conv_transpose2d_hip(x, self.weight,
                                                             self.stride, self.padding, self.output_padding, self.groups)
        
        # Add bias if present
        if self.bias:
            # PyTorch's ConvTranspose2d adds bias per output channel, which is (N, C, H, W).
            # The bias tensor is (C_out,).
            # We need to expand it to (N, C_out, 1, 1) for broadcasting.
            bias_expanded = self.bias_param.view(1, -1, 1, 1).expand_as(output)
            output = output + bias_expanded
        
        return output