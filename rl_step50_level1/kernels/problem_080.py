import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_asymmetric_kernel_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv2d_asymmetric_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int D_h, int D_w) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out
        int w_out = idx % ((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w);
        int h_out = (idx / ((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w)) % ((H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h);
        int c_out = (idx / ((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h) % C_out);
        int n = idx / (C_out * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w);

        float sum = 0.0f;
        // Loop over input channels
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Loop over kernel elements
            for (int k_h = 0; k_h < K_h; ++k_h) {
                for (int k_w = 0; k_w < K_w; ++k_w) {
                    // Calculate input spatial coordinates
                    int h_in = h_out * S_h + k_h * D_h - P_h;
                    int w_in = w_out * S_w + k_w * D_w - P_w;

                    // Check bounds for input
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        // Calculate flattened indices
                        int input_idx = n * (C_in * H_in * W_in) + c_in * (H_in * W_in) + h_in * W_in + w_in;
                        int weight_idx = c_out * (C_in * K_h * K_w) + c_in * (K_h * K_w) + k_h * K_w + k_w;
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }

        // Add bias if provided
        if (bias != nullptr) {
            sum += bias[c_out];
        }

        // Store result
        int output_idx = n * (C_out * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w) +
                         c_out * ((H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w) +
                         h_out * ((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w) + w_out;
        output[output_idx] = sum;
    }
}

torch::Tensor conv2d_asymmetric_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();
    if (bias.defined()) {
        bias = bias.contiguous();
    }

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Calculate output dimensions based on PyTorch's conv2d formula
    int H_out = (H_in + 2 * padding_h - dilation_h * (K_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (K_w - 1) - 1) / stride_w + 1;

    // Create output tensor
    torch::Tensor output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv2d_asymmetric_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.defined() ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w
    );

    return output;
}
"""

conv2d_asymmetric = load_inline(
    name="conv2d_asymmetric",
    cpp_sources=conv2d_asymmetric_kernel_cpp_source,
    functions=["conv2d_asymmetric_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: tuple = (0, 0), dilation: tuple = (1, 1), bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weight and bias tensors for the custom kernel
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1]))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.conv2d_asymmetric = conv2d_asymmetric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the convolution operation
        return self.conv2d_asymmetric.conv2d_asymmetric_hip(
            x,
            self.weight,
            self.bias,
            self.stride,
            self.stride,
            self.padding[0],
            self.padding[1],
            self.dilation[0],
            self.dilation[1]
        )