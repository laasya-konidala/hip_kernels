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

__global__ void conv_transpose2d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in - 1) * S_h + K_h - 2 * P_h * (W_in - 1) * S_w + K_w - 2 * P_w;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out
        int w_out = idx % ((W_in - 1) * S_w + K_w - 2 * P_w);
        int h_out = (idx / ((W_in - 1) * S_w + K_w - 2 * P_w)) % ((H_in - 1) * S_h + K_h - 2 * P_h);
        int c_out = (idx / (((W_in - 1) * S_w + K_w - 2 * P_w) * ((H_in - 1) * S_h + K_h - 2 * P_h))) % C_out;
        int n = idx / (C_out * ((W_in - 1) * S_w + K_w - 2 * P_w) * ((H_in - 1) * S_h + K_h - 2 * P_h));

        // Calculate input spatial coordinates (h_in, w_in) that contribute to output (h_out, w_out)
        // For transposed convolution, the input coordinates are calculated as:
        // h_in = h_out / S_h
        // w_in = w_out / S_w
        int h_in = h_out / S_h;
        int w_in = w_out / S_w;

        // Check if the calculated input coordinates are within the bounds of the input tensor
        if (h_in < H_in && w_in < W_in) {
            // Initialize accumulator for the output pixel
            float sum = 0.0f;

            // Iterate over input channels (C_in)
            for (int c_in = 0; c_in < C_in; ++c_in) {
                // Calculate the index for the input element (n, c_in, h_in, w_in)
                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;

                // Iterate over kernel spatial dimensions (K_h, K_w)
                for (int k_h = 0; k_h < K_h; ++k_h) {
                    for (int k_w = 0; k_w < K_w; ++k_w) {
                        // Calculate the index for the weight element (c_out, c_in, k_h, k_w)
                        int weight_idx = c_out * C_in * K_h * K_w + c_in * K_h * K_w + k_h * K_w + k_w;

                        // Add the product of input and weight to the accumulator
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }

            // Add bias if provided
            if (bias != nullptr) {
                sum += bias[c_out];
            }

            // Calculate the index for the output element (n, c_out, h_out, w_out)
            int output_idx = n * C_out * ((H_in - 1) * S_h + K_h - 2 * P_h) * ((W_in - 1) * S_w + K_w - 2 * P_w) +
                             c_out * ((H_in - 1) * S_h + K_h - 2 * P_h) * ((W_in - 1) * S_w + K_w - 2 * P_w) +
                             h_out * ((W_in - 1) * S_w + K_w - 2 * P_w) + w_out;

            // Store the result in the output tensor
            output[output_idx] = sum;
        }
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h, int stride_w,
    int padding_h, int padding_w) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();
    if (bias.defined()) {
        bias = bias.contiguous();
    }

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Output spatial dimensions are calculated based on the transposed convolution formula:
    // output_size = (input_size - 1) * stride + kernel_size - 2 * padding
    int H_out = (H_in - 1) * stride_h + K_h - 2 * padding_h;
    int W_out = (W_in - 1) * stride_w + K_w - 2 * padding_w;

    // Create the output tensor with the calculated shape and same options (dtype, device) as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.defined() ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        stride_h, stride_w,
        padding_h, padding_w);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weight and bias tensors for the custom kernel
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1]))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.conv_transpose2d = conv_transpose2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        return self.conv_transpose2d.conv_transpose2d_hip(
            x,
            self.weight,
            self.bias,
            self.stride[0],
            self.stride[1],
            self.padding[0],
            self.padding[1]
        )