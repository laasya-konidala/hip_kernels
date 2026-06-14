import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_asymmetric_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv2d_asymmetric_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P, int D, int G) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in + 2 * P - D * (K - 1) - 1) / S * (W_in + 2 * P - D * (K - 1) - 1) / S;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out
        int w_out = idx % (W_in + 2 * P - D * (K - 1) - 1) / S;
        int h_out = (idx / (W_in + 2 * P - D * (K - 1) - 1) / S) % (H_in + 2 * P - D * (K - 1) - 1) / S;
        int c_out = (idx / ((W_in + 2 * P - D * (K - 1) - 1) / S * (H_in + 2 * P - D * (K - 1) - 1) / S)) % C_out;
        int n = idx / (C_out * (H_in + 2 * P - D * (K - 1) - 1) / S * (W_in + 2 * P - D * (K - 1) - 1) / S);

        float sum = 0.0f;
        // Calculate input channel index for grouped convolution
        int c_in_group = c_out % (C_in / G);

        // Iterate over input channels in the group
        for (int c_in = c_in_group; c_in < C_in; c_in += G) {
            // Iterate over kernel elements
            for (int k_h = 0; k_h < K; ++k_h) {
                for (int k_w = 0; k_w < K; ++k_w) {
                    // Calculate input spatial coordinates
                    int h_in = h_out * S + k_h * D - P;
                    int w_in = w_out * S + k_w * D - P;

                    // Check bounds for input
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        // Calculate flattened indices
                        int input_idx = n * (C_in * H_in * W_in) + c_in * (H_in * W_in) + h_in * W_in + w_in;
                        int weight_idx = c_out * (C_in / G * K * K) + c_in * (K * K) + k_h * K + k_w;
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
        // Calculate output flattened index
        int output_idx = n * (C_out * (H_in + 2 * P - D * (K - 1) - 1) / S * (W_in + 2 * P - D * (K - 1) - 1) / S) +
                         c_out * ((H_in + 2 * P - D * (K - 1) - 1) / S * (W_in + 2 * P - D * (K - 1) - 1) / S) +
                         h_out * (W_in + 2 * P - D * (K - 1) - 1) / S + w_out;
        output[output_idx] = sum;
    }
}

torch::Tensor conv2d_asymmetric_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel, K = weight.size(2) = weight.size(3)

    // Stride, padding, dilation, and groups are provided as single integers
    // They are expanded to tuples if needed by PyTorch's native conv2d
    int S = stride;
    int P = padding;
    int D = dilation;
    int G = groups;

    // Calculate output dimensions based on the given formula
    int H_out = (H_in + 2 * P - D * (K - 1) - 1) / S + 1;
    int W_out = (W_in + 2 * P - D * (K - 1) - 1) / S + 1;

    // Create the output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv2d_asymmetric_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, S, P, D, G);

    return output;
}
"""

conv2d_asymmetric = load_inline(
    name="conv2d_asymmetric",
    cpp_sources=conv2d_asymmetric_cpp_source,
    functions=["conv2d_asymmetric_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the custom kernel
        # PyTorch's nn.Conv2d creates a weight tensor of shape (out_channels, in_channels // groups, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size))
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        # The custom kernel does not support bias, so we ignore the bias parameter
        # If bias is required, it would need to be added separately after the convolution
        # self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP convolution kernel
        # The weight tensor is (out_channels, in_channels // groups, kernel_size, kernel_size)
        # The custom kernel expects (out_channels, in_channels // groups * kernel_size * kernel_size)
        # So we need to flatten the weight tensor along the spatial dimensions (kernel_size, kernel_size)
        # This is done by reshaping (out_channels, in_channels // groups, kernel_size, kernel_size)
        # to (out_channels, in_channels // groups * kernel_size * kernel_size)
        flattened_weight = self.weight.view(self.weight.size(0), -1)
        return conv2d_asymmetric.conv2d_asymmetric_hip(
            x,
            flattened_weight,
            self.stride,
            self.padding,
            self.dilation,
            self.groups
        )