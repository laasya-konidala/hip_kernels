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
    int C_out, int K_d, int K_h, int K_w,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int OP_d, int OP_h, int OP_w,
    int G) {

    // Calculate global index for the output tensor
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the output tensor
    int total_output_elements = N * C_out * (D_in * S_d - P_d + OP_d) * (H_in * S_h - P_h + OP_h) * (W_in * S_w - P_w + OP_w);

    if (n_idx < total_output_elements) {
        // Decompose the linear index 'n_idx' into 5D coordinates (N, C_out, D_out, H_out, W_out)
        int w_out = n_idx % ((D_in * S_d - P_d + OP_d) * (H_in * S_h - P_h + OP_h) * (W_in * S_w - P_w + OP_w));
        int h_out = (w_out / ((D_in * S_d - P_d + OP_d) * (H_in * S_h - P_h + OP_h))) % (H_in * S_h - P_h + OP_h);
        int d_out = (w_out / ((H_in * S_h - P_h + OP_h) * (W_in * S_w - P_w + OP_w))) % (D_in * S_d - P_d + OP_d);
        int c_out = (n_idx / ((D_in * S_d - P_d + OP_d) * (H_in * S_h - P_h + OP_h) * (W_in * S_w - P_w + OP_w))) % C_out;
        int n = n_idx / (C_out * (D_in * S_d - P_d + OP_d) * (H_in * S_h - P_h + OP_h) * (W_in * S_w - P_w + OP_w));

        // Calculate input spatial coordinates (d_in, h_in, w_in) using transposed convolution formula
        // d_out = (d_in - 1) * S_d - P_d + K_d + OP_d
        // h_out = (h_in - 1) * S_h - P_h + K_h + OP_h
        // w_out = (w_in - 1) * S_w - P_w + K_w + OP_w
        int d_in = (d_out + P_d - OP_d - K_d + S_d - 1) / S_d;
        int h_in = (h_out + P_h - OP_h - K_h + S_h - 1) / S_h;
        int w_in = (w_out + P_w - OP_w - K_w + S_w - 1) / S_w;

        // Check if the calculated input coordinates are within the bounds of the input tensor
        if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
            float sum = 0.0f;
            // Group index for grouped convolution
            int g_idx = c_out / (C_in / G);

            // Iterate over input channels (C_in)
            for (int c_in = g_idx * (C_in / G); c_in < (g_idx + 1) * (C_in / G); ++c_in) {
                // Iterate over kernel dimensions (K_d, K_h, K_w)
                for (int k_d = 0; k_d < K_d; ++k_d) {
                    for (int k_h = 0; k_h < K_h; ++k_h) {
                        for (int k_w = 0; k_w < K_w; ++k_w) {
                            // Calculate input spatial offset
                            int input_offset = n * C_in * D_in * H_in * W_in +
                                              c_in * D_in * H_in * W_in +
                                              d_in * H_in * W_in +
                                              h_in * W_in +
                                              w_in;

                            // Calculate weight offset
                            int weight_offset = c_out * (C_in / G) * K_d * K_h * K_w +
                                               c_in % (C_in / G) * K_d * K_h * K_w +
                                               k_d * K_h * K_w +
                                               k_h * K_w +
                                               k_w;

                            sum += input[input_offset] * weight[weight_offset];
                        }
                    }
                }
            }
            output[n_idx] = sum;
        } else {
            output[n_idx] = 0.0f; // Pad with zeros if out of bounds
        }
    }
}

torch::Tensor conv_transpose3d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int output_padding_d, int output_padding_h, int output_padding_w,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    // Calculate output spatial dimensions using transposed convolution formula
    int D_out = D_in * stride_d - padding_d + K_d + output_padding_d;
    int H_out = H_in * stride_h - padding_h + K_h + output_padding_h;
    int W_out = W_in * stride_w - padding_w + K_w + output_padding_w;

    // Create the output tensor on the same device as input
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_output_elements = N * C_out * D_out * H_out * W_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    conv_transpose3d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, K_d, K_h, K_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        output_padding_d, output_padding_h, output_padding_w,
        groups
    );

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv_transpose3d_op = conv_transpose3d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        output = self.conv_transpose3d_op.conv_transpose3d_hip(
            x,
            self.weight,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups
        )

        # Add bias if it exists
        if self.bias is not None:
            # Bias addition for 3D convolution output (N, C, D, H, W)
            # PyTorch's F.conv_transpose3d handles bias addition internally if bias is provided,
            # but our custom kernel does not. So we manually add it here.
            # This is a simple channel-wise addition.
            output = output + self.bias.view(1, -1, 1, 1, 1).expand_as(output)

        return output