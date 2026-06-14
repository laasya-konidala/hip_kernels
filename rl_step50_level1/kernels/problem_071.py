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
        // h_in = (h_out - K + 2*P) / S
        // w_in = (w_out - K + 2*P) / S
        // We need to ensure these calculations are correct for the specific padding and output_padding.
        // The provided formula assumes standard transposed convolution behavior.
        int h_in = (h_out - K + 2 * P) / S;
        int w_in = (w_out - K + 2 * P) / S;

        // Check bounds for input coordinates
        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
            // Calculate the starting index for the current output channel's kernel slice
            // This is necessary because PyTorch's conv_transpose2d allows different weights for each output channel.
            int weight_offset = c_out * C_in * K * K;

            // Perform the convolution operation for the current output element
            // This is a simplified version of the convolution sum: sum_k sum_l weight[k][l] * input[h_in + k][w_in + l]
            // Adjusted for PyTorch's NCHW format and the specific kernel layout.
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                for (int l = 0; l < K; ++l) {
                    // Calculate input spatial index for the current kernel element (k, l)
                    int h_input_idx = h_in + k;
                    int w_input_idx = w_in + l;

                    // Check bounds for input coordinates (again, for safety, though usually covered by h_in, w_in checks)
                    if (h_input_idx >= 0 && h_input_idx < H_in && w_input_idx >= 0 && w_input_idx < W_in) {
                        // Calculate flattened index for input (N, C_in, H_in, W_in)
                        int input_idx = n * C_in * H_in * W_in + c_out / G * H_in * W_in + h_input_idx * W_in + w_input_idx;
                        // Calculate flattened index for weight (C_out, C_in/G, K, K)
                        int weight_idx = weight_offset + (c_out % G) * K * K + k * K + l;

                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
            // Store the result in the output tensor
            output[idx] = sum;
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

    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size (assuming square kernel, KxK)

    // Stride, padding, and output_padding are provided as single integers
    // For nn.ConvTranspose2d, these parameters are broadcast to (H, W) if a single integer is given.
    int S = stride; // Stride
    int P = padding; // Padding
    int OP = output_padding; // Output padding

    // Calculate output spatial dimensions based on the transposed convolution formula
    // Output height: S * (H_in - 1) + K - 2*P + OP
    // Output width: S * (W_in - 1) + K - 2*P + OP
    int H_out = S * (H_in - 1) + K - 2 * P + OP;
    int W_out = S * (W_in - 1) + K - 2 * P + OP;

    // Create the output tensor on the CUDA device with the calculated shape and data type
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    // Total number of output elements (N * C_out * H_out * W_out)
    int total_output_elements = N * C_out * H_out * W_out;
    // Calculate the number of blocks needed
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        weight.data_ptr<float>(),    // Pointer to weight data
        output.data_ptr<float>(),    // Pointer to output data
        N, C_in, H_in, W_in,         // Input dimensions
        C_out, K, S, P, OP, G        // Output channels, kernel size, stride, padding, output padding, groups
    );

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
        # Initialize the custom HIP function with the provided parameters
        self.conv_transpose2d_hip = conv_transpose2d.conv_transpose2d_hip
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        # Create weight tensor and move it to the CUDA device
        # PyTorch's nn.ConvTranspose2d creates weights of shape (in_channels, out_channels // groups, kernel_size, kernel_size)
        self.weight = torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size).cuda()
        # If bias is True, create a bias tensor and move it to the CUDA device
        if bias:
            self.bias = torch.randn(out_channels).cuda()
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP transposed convolution function
        # The weight tensor is passed as an argument to the custom kernel
        output = self.conv_transpose2d_hip(x, self.weight, self.stride, self.padding, self.output_padding, self.groups)
        
        # If bias is enabled, add the bias tensor to the output
        if self.bias is not None:
            # PyTorch's nn.ConvTranspose2d adds bias per output channel, which is a 1D tensor of shape (out_channels)
            # The output tensor is 4D (N, C, H, W). We need to broadcast the bias correctly.
            # For NCHW format, adding a 1D bias tensor (out_channels) to a 4D tensor (N, C, H, W)
            # is equivalent to output + bias.view(1, C, 1, 1).
            output = output + self.bias.view(1, -1, 1, 1)
        
        return output

# Test code
batch_size = 8
in_channels = 32
out_channels = 32
kernel_size = 3
# large asymmetric input
height_in = 512
width_in = 1024

def get_inputs():
    x = torch.rand(batch_size, in_channels, height_in, width_in).cuda()
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization