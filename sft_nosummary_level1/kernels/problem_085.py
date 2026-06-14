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
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int D_h, int D_w) {

    int n_idx = blockIdx.x;
    int total_output_elements = N * C_out * H_out * W_out;

    if (n_idx < total_output_elements) {
        int w_out = n_idx % W_out;
        int h_out = (n_idx / W_out) % H_out;
        int c_out = (n_idx / (W_out * H_out)) % C_out;
        int n = n_idx / (W_out * H_out * C_out);

        float sum = 0.0f;
        int c_in = c_out; // For depthwise conv, input and output channel are the same

        // Calculate input dimensions
        int H_in_eff = H_in + 2 * P_h;
        int W_in_eff = W_in + 2 * P_w;

        // Iterate over kernel elements
        for (int k_h = 0; k_h < K_h; ++k_h) {
            for (int k_w = 0; k_w < K_w; ++k_w) {
                int h_in = h_out * S_h + k_h * D_h - P_h;
                int w_in = w_out * S_w + k_w * D_w - P_w;

                // Check bounds for input
                if (h_in >= 0 && h_in < H_in_eff && w_in >= 0 && w_in < W_in_eff) {
                    // Calculate effective input indices (considering padding)
                    int input_idx = n * C_in * H_in_eff * W_in_eff +
                                    c_in * H_in_eff * W_in_eff +
                                    h_in * W_in_eff +
                                    w_in;

                    int weight_idx = c_out * K_h * K_w +
                                     k_h * K_w +
                                     k_w;

                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }

        output[n * C_out * H_out * W_out +
               c_out * H_out * W_out +
               h_out * W_out +
               w_out] = sum;
    }
}

torch::Tensor depthwise_conv2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w) {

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
    int K_h = weight.size(1);
    int K_w = weight.size(2);

    // Calculate output dimensions
    int H_out = (H_in + 2 * padding_h - dilation_h * (K_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (K_w - 1) - 1) / stride_w + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Launch kernel
    const int block_size = 256;
    const int total_output_elements = N * C_out * H_out * W_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, H_out, W_out,
        K_h, K_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size_h, kernel_size_w))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        self.stride_h = stride_h
        self.stride_w = stride_w
        self.padding_h = padding_h
        self.padding_w = padding_w
        self.dilation_h = dilation_h
        self.dilation_w = dilation_w
        self.groups = groups
        self.depthwise_conv2d = depthwise_conv2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Perform depthwise convolution using custom HIP kernel
        output = self.depthwise_conv2d.depthwise_conv2d_hip(
            x,
            self.weight,
            self.stride_h,
            self.stride_w,
            self.padding_h,
            self.padding_w,
            self.dilation_h,
            self.dilation_w
        )

        # Add bias if present
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1)

        return output