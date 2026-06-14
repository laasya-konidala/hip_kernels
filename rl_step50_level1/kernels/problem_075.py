import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose2d_asymmetric_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose2d_asymmetric_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int D_h, int D_w,
    int G) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * H_out * W_out;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out coordinates
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c_out = (idx / (W_out * H_out)) % C_out;
        int n = idx / (W_out * H_out * C_out);

        // Calculate input spatial coordinates (h_in, w_in) that contribute to output (h_out, w_out)
        // For transposed convolution, the mapping is:
        // h_in = (h_out - 1) * S_h - P_h + K_h - 1
        // w_in = (w_out - 1) * S_w - P_w + K_w - 1
        int h_in = (h_out - 1) * S_h - P_h + K_h - 1;
        int w_in = (w_out - 1) * S_w - P_w + K_w - 1;

        // Initialize accumulator for the output pixel
        float sum = 0.0f;

        // Determine the group index for the current output channel
        int g_out = c_out / (C_out / G);

        // Iterate over input channels (C_in) for the current group
        for (int c_in = g_out * (C_in / G); c_in < (g_out + 1) * (C_in / G); ++c_in) {
            // Iterate over kernel elements (K_h, K_w)
            for (int k_h = 0; k_h < K_h; ++k_h) {
                for (int k_w = 0; k_w < K_w; ++k_w) {
                    // Calculate the input spatial coordinate for the current kernel element
                    // with dilation applied: h_in_coord = h_in + k_h * D_h
                    // and w_in_coord = w_in + k_w * D_w
                    int h_in_coord = h_in + k_h * D_h;
                    int w_in_coord = w_in + k_w * D_w;

                    // Check if the input coordinate (h_in_coord, w_in_coord) is within the input tensor bounds
                    if (h_in_coord >= 0 && h_in_coord < H_in && w_in_coord >= 0 && w_in_coord < W_in) {
                        // Calculate linear indices for input (n, c_in, h_in_coord, w_in_coord)
                        // and weight (c_out, c_in, k_h, k_w)
                        int input_idx = n * (C_in * H_in * W_in) + c_in * (H_in * W_in) + h_in_coord * W_in + w_in_coord;
                        int weight_idx = c_out * (C_in * K_h * K_w) + c_in * (K_h * K_w) + k_h * K_w + k_w;

                        // Accumulate the product of input and weight
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }

        // Store the accumulated sum in the output tensor
        // The output tensor has shape (N, C_out, H_out, W_out)
        // The linear index for (n, c_out, h_out, w_out) is:
        // n * (C_out * H_out * W_out) + c_out * (H_out * W_out) + h_out * W_out + w_out
        int output_idx = n * (C_out * H_out * W_out) + c_out * (H_out * W_out) + h_out * W_out + w_out;
        output[output_idx] = sum;

        // Add bias if it's provided
        if (bias != nullptr) {
            output[output_idx] += bias[c_out];
        }
    }
}

torch::Tensor conv_transpose2d_asymmetric_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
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

    // Calculate output spatial dimensions based on the transposed convolution formula
    // H_out = (H_in - 1) * S_h + K_h - 2 * P_h
    // W_out = (W_in - 1) * S_w + K_w - 2 * P_w
    int H_out = (H_in - 1) * stride_h + K_h - 2 * padding_h;
    int W_out = (W_in - 1) * stride_w + K_w - 2 * padding_w;

    // Create the output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose2d_asymmetric_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.defined() ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

conv_transpose2d_asymmetric = load_inline(
    name="conv_transpose2d_asymmetric",
    cpp_sources=conv_transpose2d_asymmetric_cpp_source,
    functions=["conv_transpose2d_asymmetric_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the custom HIP function with the provided parameters
        self.conv_transpose2d_asymmetric = conv_transpose2d_asymmetric
        self.stride_h, self.stride_w = stride
        self.padding_h, self.padding_w = padding
        self.dilation_h, self.dilation_w = dilation
        self.groups = groups
        self.bias = bias

        # Create weight and bias tensors, and move them to the GPU
        self.weight = torch.randn(out_channels, in_channels // groups, kernel_size[0], kernel_size[1]).cuda()
        if bias:
            self.bias = torch.randn(out_channels).cuda()
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP transposed convolution function
        return self.conv_transpose2d_asymmetric.conv_transpose2d_asymmetric_hip(
            x,
            self.weight,
            self.bias,
            self.stride_h, self.stride_w,
            self.padding_h, self.padding_w,
            self.dilation_h, self.dilation_w,
            self.groups
        )