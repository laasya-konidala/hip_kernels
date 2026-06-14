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
#include <vector>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int K_d, int K_h, int K_w,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int OP_d, int OP_h, int OP_w,
    int G) {

    int n_idx = blockIdx.x;
    int total_output_elements = N * C_out * D_out * H_out * W_out;
    if (n_idx < total_output_elements) {
        int w_out = n_idx % W_out;
        int h_out = (n_idx / W_out) % H_out;
        int d_out = (n_idx / (W_out * H_out)) % D_out;
        int c_out = (n_idx / (W_out * H_out * D_out)) % C_out;
        int n = n_idx / (W_out * H_out * D_out * C_out);

        float sum = 0.0f;
        int group_idx = c_out / (C_out / G);
        int Cg_in = C_in / G;
        int Cg_out = C_out / G;

        for (int c_in_g = 0; c_in_g < Cg_in; ++c_in_g) {
            int c_in = group_idx * Cg_in + c_in_g;
            for (int k_d = 0; k_d < K_d; ++k_d) {
                int d_in = d_out - OP_d - k_d * S_d + P_d;
                if (d_in < 0 || d_in >= D_in) continue;
                for (int k_h = 0; k_h < K_h; ++k_h) {
                    int h_in = h_out - OP_h - k_h * S_h + P_h;
                    if (h_in < 0 || h_in >= H_in) continue;
                    for (int k_w = 0; k_w < K_w; ++k_w) {
                        int w_in = w_out - OP_w - k_w * S_w + P_w;
                        if (w_in < 0 || w_in >= W_in) continue;

                        int input_idx = n * (C_in * D_in * H_in * W_in) +
                                         c_in * (D_in * H_in * W_in) +
                                         d_in * (H_in * W_in) +
                                         h_in * W_in +
                                         w_in;

                        int weight_idx = c_out * (Cg_in * K_d * K_h * K_w) +
                                         c_in_g * (K_d * K_h * K_w) +
                                         k_d * (K_h * K_w) +
                                         k_h * K_w +
                                         k_w;

                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
        output[n_idx] = sum;
    }
}

torch::Tensor conv_transpose3d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int K_d, int K_h, int K_w,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int OP_d, int OP_h, int OP_w,
    int G) {

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_output_elements = N * C_out * D_out * H_out * W_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        K_d, K_h, K_w,
        S_d, S_h, S_w,
        P_d, P_h, P_w,
        OP_d, OP_h, OP_w,
        G);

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
        self.conv_transpose3d = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, groups=groups, bias=bias)
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        N, C_in, D_in, H_in, W_in = x.shape
        C_out = self.conv_transpose3d.out_channels
        D_out, H_out, W_out = self.conv_transpose3d._output_padding(x.shape, self.output_padding, self.stride, self.padding, self.kernel_size)

        weight = self.conv_transpose3d.weight
        K_d, K_h, K_w = self.kernel_size
        S_d, S_h, S_w = self.stride
        P_d, P_h, P_w = self.padding
        OP_d, OP_h, OP_w = self.output_padding
        G = self.groups

        return conv_transpose3d.conv_transpose3d_hip(
            x,
            weight,
            N, C_in, D_in, H_in, W_in,
            C_out, D_out, H_out, W_out,
            K_d, K_h, K_w,
            S_d, S_h, S_w,
            P_d, P_h, P_w,
            OP_d, OP_h, OP_w,
            G
        )