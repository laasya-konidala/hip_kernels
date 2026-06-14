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

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size, int stride, int padding) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C * H_out * W_out;

    if (idx < total_elements_out) {
        // Decompose idx into N, C, H_out, W_out
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / (W_out * H_out)) % C;
        int n = idx / (W_out * H_out * C);

        float sum = 0.0f;
        // Calculate input window for the current output pixel
        int h_start = h_out * stride - padding;
        int w_start = w_out * stride - padding;

        // Iterate over the kernel
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                // Check bounds for input
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    // Calculate linear index for input (NCHW format)
                    int input_idx = n * (C * H_in * W_in) + c * (H_in * W_in) + h_in * W_in + w_in;
                    // Calculate linear index for weight (CkHkWk format)
                    // For depthwise, C=1, so it's effectively (1, kernel_size, kernel_size)
                    int weight_idx = c * (kernel_size * kernel_size) + kh * kernel_size + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
        // Calculate linear index for output (NCHW format)
        int output_idx = n * (C * H_out * W_out) + c * (H_out * W_out) + h_out * W_out + w_out;
        output[output_idx] = sum;
    }
}

torch::Tensor depthwise_conv2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output dimensions based on the given formula
    // L_out = floor((L_in + 2*padding - dilation*(kernel_size-1) - 1)/stride) + 1
    // For depthwise conv, dilation is always 1
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    // Create the output tensor with the calculated shape and same options (dtype, device) as input
    auto output = torch::zeros({N, C, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_elements_out = N * C * H_out * W_out;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the depthwise convolution
        # For depthwise, out_channels must be a multiple of in_channels
        # and the effective number of channels for the kernel is in_channels
        self.weight = nn.Parameter(torch.randn(out_channels, 1, kernel_size, kernel_size))
        self.stride = stride
        self.padding = padding
        self.kernel_size = kernel_size
        self.depthwise_conv2d = depthwise_conv2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for depthwise convolution
        # The weight tensor is (out_channels, 1, kernel_size, kernel_size)
        # We pass kernel_size, stride, and padding as separate arguments
        return self.depthwise_conv2d.depthwise_conv2d_hip(x, self.weight, self.kernel_size, self.stride, self.padding)