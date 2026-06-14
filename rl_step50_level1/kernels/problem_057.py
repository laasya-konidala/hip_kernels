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
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P, int OP, int G) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in - 1) * S + OP * (H_in - 1) + K - P;
    int total_output_elements_w = N * C_out * (W_in - 1) * S + OP * (W_in - 1) + K - P;

    if (idx < total_output_elements * total_output_elements_w) {
        // Decompose flattened output index to 4D coordinates (N, C_out, H_out, W_out)
        int w_out = idx % total_output_elements_w;
        int h_out = (idx / total_output_elements_w) % total_output_elements;
        int c_out = (idx / (total_output_elements_w * total_output_elements)) % C_out;
        int n = idx / (total_output_elements_w * total_output_elements * C_out);

        // Calculate input spatial coordinates (h_in, w_in) that contribute to output (h_out, w_out)
        // For transposed convolution, the mapping is:
        // h_in = (h_out - K + P) / S
        // w_in = (w_out - K + P) / S
        int h_in = (h_out - K + P) / S;
        int w_in = (w_out - K + P) / S;

        // Check bounds for input coordinates (h_in, w_in)
        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
            // Calculate the starting index for the kernel slice in the weight tensor
            // The weight tensor has shape (C_in, C_out/G, K, K)
            // For group g, the slice is (C_in, c_out % (C_out/G), K, K)
            int g_idx = c_out / (C_out / G);
            int c_in_start = g_idx * C_in / G;
            int c_in_end = c_in_start + C_in / G - 1;

            float sum = 0.0f;
            // Iterate over input channels (C_in)
            for (int c_in = c_in_start; c_in <= c_in_end; ++c_in) {
                // Calculate index for input (N, C_in, H_in, W_in)
                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;

                // Calculate index for weight (C_in, C_out/G, K, K)
                // The weight slice for group g is (C_in, c_out % (C_out/G), K, K)
                int weight_idx = c_in * (C_out / G) * K * K + (c_out % (C_out / G)) * K * K;

                // Iterate over kernel elements (K, K)
                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        // Calculate index for weight (C_in, C_out/G, K, K)
                        int weight_kernel_idx = weight_idx + k_h * K + k_w;
                        sum += input[input_idx] * weight[weight_kernel_idx];
                    }
                }
            }
            // Store the computed sum in the output tensor
            // Output tensor has shape (N, C_out, H_out, W_out)
            int output_idx = n * C_out * total_output_elements * total_output_elements_w +
                             c_out * total_output_elements * total_output_elements_w +
                             h_out * total_output_elements_w + w_out;
            output[output_idx] = sum;
        }
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int output_padding,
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

    int C_out = weight.size(1) * groups;
    int K = weight.size(2); // Kernel size (assuming square kernel)

    // Stride, padding, and output padding are provided as single integers
    // For nn.ConvTranspose2d, if a single integer is provided, it is used for both dimensions
    int S = stride;
    int P = padding;
    int OP = output_padding;

    // Calculate output spatial dimensions
    // For transposed convolution, the output spatial dimensions are calculated as:
    // H_out = (H_in - 1) * S + K - P + OP
    // W_out = (W_in - 1) * S + K - P + OP
    int H_out = (H_in - 1) * S + K - P + OP;
    int W_out = (W_in - 1) * S + K - P + OP;

    // Create the output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    int total_output_elements = H_out * W_out;
    int total_output_elements_w = W_out;
    int total_elements = N * C_out * total_output_elements;

    // Calculate grid dimensions to cover all output elements
    int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, S, P, OP, groups);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the transposed convolution
        # nn.ConvTranspose2d creates a weight tensor of shape (in_channels, out_channels // groups, kernel_size, kernel_size)
        # We need to permute it to (out_channels // groups, in_channels, kernel_size, kernel_size) for our custom kernel
        self.weight = nn.Parameter(torch.randn(out_channels // groups, in_channels, kernel_size, kernel_size))
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.conv_transpose2d = conv_transpose2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        # The weight tensor needs to be permuted to match the expected format (C_out/G, C_in, K, K)
        # and moved to the device where the input tensor is located.
        weight_permuted = self.weight.permute(0, 2, 3, 1).contiguous().to(x.device)
        return self.conv_transpose2d.conv_transpose2d_hip(
            x,
            weight_permuted,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups
        )