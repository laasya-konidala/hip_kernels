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
#include <cmath> // For floorf

// Helper function to calculate output dimensions
void calculate_output_dimensions(int N, int C_in, int D_in, int H_in, int W_in,
                                int C_out, int K_d, int K_h, int K_w,
                                int S_d, int S_h, int S_w,
                                int P_d, int P_h, int P_w,
                                int OP_d, int OP_h, int OP_w,
                                int& D_out, int& H_out, int& W_out) {
    D_out = S_d * (D_in - 1) + K_d - 2 * P_d + OP_d;
    H_out = S_h * (H_in - 1) + K_h - 2 * P_h + OP_h;
    W_out = S_w * (W_in - 1) + K_w - 2 * P_w + OP_w;
}

__global__ void conv_transpose3d_kernel(const float* input, const float* weight, float* output,
                                       int N, int C_in, int D_in, int H_in, int W_in,
                                       int C_out, int K_d, int K_h, int K_w,
                                       int S_d, int S_h, int S_w,
                                       int P_d, int P_h, int P_w,
                                       int OP_d, int OP_h, int OP_w) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        int D_out, H_out, W_out;
        calculate_output_dimensions(N, C_in, D_in, H_in, W_in,
                                   C_out, K_d, K_h, K_w,
                                   S_d, S_h, S_w,
                                   P_d, P_h, P_w,
                                   OP_d, OP_h, OP_w,
                                   D_out, H_out, W_out);

        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum = 0.0f;
                    for (int c_in = 0; c_in < C_in; ++c_in) {
                        for (int k_d = 0; k_d < K_d; ++k_d) {
                            for (int k_h = 0; k_h < K_h; ++k_h) {
                                for (int k_w = 0; k_w < K_w; ++k_w) {
                                    int d_in = d_out - k_d + P_d;
                                    int h_in = h_out - k_h + P_h;
                                    int w_in = w_out - k_w + P_w;

                                    if (d_in >= 0 && d_in < D_in &&
                                        h_in >= 0 && h_in < H_in &&
                                        w_in >= 0 && w_in < W_in) {
                                        int input_idx = n_idx * C_in * D_in * H_in * W_in +
                                                        c_in * D_in * H_in * W_in +
                                                        d_in * H_in * W_in +
                                                        h_in * W_in +
                                                        w_in;
                                        int weight_idx = c_idx * C_in * K_d * K_h * K_w +
                                                         c_in * K_d * K_h * K_w +
                                                         k_d * K_h * K_w +
                                                         k_h * K_w +
                                                         k_w;
                                        sum += input[input_idx] * weight[weight_idx];
                                    }
                                }
                            }
                        }
                    }
                    int output_idx = n_idx * C_out * D_out * H_out * W_out +
                                     c_idx * D_out * H_out * W_out +
                                     d_out * H_out * W_out +
                                     h_out * W_out +
                                     w_out;
                    output[output_idx] = sum;
                }
            }
        }
    }
}

torch::Tensor conv_transpose3d_hip(torch::Tensor input, torch::Tensor weight,
                                   int S_d, int S_h, int S_w,
                                   int P_d, int P_h, int P_w,
                                   int OP_d, int OP_h, int OP_w) {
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

    // Calculate output dimensions using the helper function
    int D_out, H_out, W_out;
    calculate_output_dimensions(N, C_in, D_in, H_in, W_in,
                               C_out, K_d, K_h, K_w,
                               S_d, S_h, S_w,
                               P_d, P_h, P_w,
                               OP_d, OP_h, OP_w,
                               D_out, H_out, W_out);

    // Create the output tensor on the same device as input
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 16; // Threads per block in X dimension
    const int block_size_y = 16; // Threads per block in Y dimension
    dim3 block_dim(block_size_x, block_size_y);
    dim3 grid_dim(ceilf(static_cast<float>(N) / block_size_x),
                  ceilf(static_cast<float>(C_out) / block_size_y));

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_transpose3d_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, K_d, K_h, K_w,
                       S_d, S_h, S_w,
                       P_d, P_h, P_w,
                       OP_d, OP_h, OP_w);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the transposed convolution
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, *kernel_size))
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        if self.bias:
            self.bias_param = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias_param = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        output = conv_transpose3d.conv_transpose3d_hip(x, self.weight,
                                                      self.stride[0], self.stride[1], self.stride[2],
                                                      self.padding[0], self.padding[1], self.padding[2],
                                                      self.output_padding[0], self.output_padding[1], self.output_padding[2])
        
        # Add bias if it exists
        if self.bias:
            # PyTorch's ConvTranspose3d adds bias per output channel, which is equivalent to broadcasting along spatial dimensions
            bias_view = self.bias_param.view(1, -1, 1, 1, 1).expand_as(output)
            output = output + bias_view
        
        return output