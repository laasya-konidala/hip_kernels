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
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int D_h, int D_w,
    int G) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int g_idx = c_out_idx / (C_out / G);
        int c_in_group_idx = c_out_idx % (C_out / G);

        for (int h_out_idx = threadIdx.x; h_out_idx < H_in * S_h; h_out_idx += blockDim.x) {
            for (int w_out_idx = 0; w_out_idx < W_in * S_w; ++w_out_idx) {
                float sum = 0.0f;
                for (int k_h_idx = 0; k_h_idx < K_h; ++k_h_idx) {
                    for (int k_w_idx = 0; k_w_idx < K_w; ++k_w_idx) {
                        int h_in_idx = (h_out_idx - k_h_idx * D_h + P_h) / S_h;
                        int w_in_idx = (w_out_idx - k_w_idx * D_w + P_w) / S_w;

                        if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                            int input_idx = n_idx * C_in * H_in * W_in +
                                            (g_idx * (C_in / G) + c_in_group_idx) * H_in * W_in +
                                            h_in_idx * W_in + w_in_idx;

                            int weight_idx = c_out_idx * (C_in / G) * K_h * K_w +
                                             c_in_group_idx * K_h * K_w +
                                             k_h_idx * K_w + k_w_idx;

                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
                int output_idx = n_idx * C_out * H_in * S_h * W_in * S_w +
                                 c_out_idx * H_in * S_h * W_in * S_w +
                                 h_out_idx * W_in * S_w + w_out_idx;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int D_h, int D_w,
    int G) {

    auto output = torch::zeros({N, C_out, H_in * S_h, W_in * S_w}, input.options());

    const int block_size_x = 256;
    const int num_blocks_x = H_in * S_h;
    const int num_blocks_y = C_out;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x);

    conv_transpose2d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        S_h, S_w,
        P_h, P_w,
        D_h, D_w,
        G);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        
        # Store the parameters for the custom kernel
        self.N = None
        self.C_in = in_channels
        self.H_in = None
        self.W_in = None
        self.C_out = out_channels
        self.K_h = kernel_size[0]
        self.K_w = kernel_size[1]
        self.S_h = stride[0]
        self.S_w = stride[1]
        self.P_h = padding[0]
        self.P_w = padding[1]
        self.D_h = dilation[0]
        self.D_w = dilation[1]
        self.G = groups
        
        # Move weight to CPU for the custom kernel
        self.weight_cpu = self.conv_transpose2d.weight.cpu()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Update dynamic dimensions
        self.N = x.size(0)
        self.H_in = x.size(2)
        self.W_in = x.size(3)

        # Call the custom HIP kernel
        return conv_transpose2d.conv_transpose2d_hip(
            x,
            self.weight_cpu,
            self.N, self.C_in, self.H_in, self.W_in,
            self.C_out, self.K_h, self.K_w,
            self.S_h, self.S_w,
            self.P_h, self.P_w,
            self.D_h, self.D_w,
            self.G
        )