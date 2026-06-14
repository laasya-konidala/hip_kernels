import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_mish_mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf

// Define the Mish activation function: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x))
__device__ float mish_activation(float x) {
    return x * tanhf(logf(1.0f + expf(x)));
}

__global__ void conv_mish_mish_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int stride, int padding) {

    int n_idx = blockIdx.x;
    int total_batches = N * C_out;

    if (n_idx < total_batches) {
        int n = n_idx / C_out;
        int c_out = n_idx % C_out;

        // Output spatial dimensions
        int H_out = (H_in + 2 * padding - K) / stride + 1;
        int W_out = (W_in + 2 * padding - K) / stride + 1;

        // Loop through output spatial locations
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                // Input spatial dimensions for convolution
                int h_start = h_out * stride - padding;
                int w_start = w_out * stride - padding;

                // Perform convolution (correlation)
                for (int c_in = 0; c_in < C_in; ++c_in) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in = h_start + k_h;
                            int w_in = w_start + k_w;

                            // Check bounds for input (implicit padding handling)
                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n * C_in * H_in * W_in +
                                                c_in * H_in * W_in +
                                                h_in * W_in + w_in;
                                int weight_idx = c_out * C_in * K * K +
                                                 c_in * K * K +
                                                 k_h * K + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }

                // Apply first Mish activation
                float val_after_first_mish = mish_activation(sum);

                // Apply second Mish activation
                float val_after_second_mish = mish_activation(val_after_first_mish);

                // Store result
                int output_idx = n * C_out * H_out * W_out +
                                 c_out * H_out * W_out +
                                 h_out * W_out + w_out;
                output[output_idx] = val_after_second_mish;
            }
        }
    }
}

torch::Tensor conv_mish_mish_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel

    // Calculate output spatial dimensions
    int H_out = (H_in + 2 * padding - K) / stride + 1;
    int W_out = (W_in + 2 * padding - K) / stride + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_batches = N * C_out;
    const int num_blocks = (total_batches + block_size - 1) / block_size;

    conv_mish_mish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, stride, padding);

    return output;
}
"""

conv_mish_mish = load_inline(
    name="conv_mish_mish",
    cpp_sources=conv_mish_mish_cpp_source,
    functions=["conv_mish_mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.conv_mish_mish = conv_mish_mish

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Extract parameters needed for the custom kernel
        weight = self.conv.weight
        bias = self.conv.bias
        stride = self.conv.stride[0] # Assuming square stride
        padding = self.conv.padding[0] # Assuming square padding
        dilation = self.conv.dilation[0] # Assuming square dilation
        groups = self.conv.groups

        # If there's a bias, we need to add it after the convolution
        # For simplicity, and because the original problem focuses on fusion,
        # we'll handle the bias addition in PyTorch and then pass to the kernel.
        # A more advanced optimization would fuse bias addition into the kernel.
        if bias is not None:
            x = self.conv.convolution(input=x, weight=weight, bias=None, stride=stride, padding=padding, dilation=dilation, groups=groups)
            x = x + bias.view(1, -1, 1, 1)
        else:
            x = self.conv.convolution(input=x, weight=weight, bias=None, stride=stride, padding=padding, dilation=dilation, groups=groups)

        # Call the fused HIP kernel for convolution followed by two Mish activations
        return self.conv_mish_mish.conv_mish_mish_hip(x, weight, stride, padding)