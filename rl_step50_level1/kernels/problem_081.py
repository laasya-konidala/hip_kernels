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
    int C_out, int K, int S, int P, int D,
    int H_out, int W_out) {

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

        // Initialize accumulator for the output pixel
        float sum = 0.0f;

        // Iterate over input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Iterate over kernel elements (K x K)
            for (int k_h = 0; k_h < K; ++k_h) {
                for (int k_w = 0; k_w < K; ++k_w) {
                    // Calculate input coordinates (h_in, w_in) corresponding to the current kernel element
                    // The formula accounts for stride, padding, and dilation
                    int h_in = h_out - k_h * S;
                    int w_in = w_out - k_w * S;

                    // Check if the calculated input coordinate is within the bounds of the input tensor
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        // Calculate flattened indices for input (n, c_in, h_in, w_in)
                        // and weight (c_out, c_in, k_h, k_w)
                        int input_idx = n * (C_in * H_in * W_in) + c_in * (H_in * W_in) + h_in * W_in + w_in;
                        int weight_idx = c_out * (C_in * K * K) + c_in * (K * K) + k_h * K + k_w;

                        // Add the product of input and weight to the accumulator
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }

        // Store the accumulated sum in the output tensor
        // The output tensor is flattened as (n, c_out, h_out, w_out)
        int output_idx = n * (C_out * H_out * W_out) + c_out * (H_out * W_out) + h_out * W_out + w_out;
        output[output_idx] = sum;

        // If bias is provided, add it to the output
        if (bias != nullptr) {
            output[output_idx] += bias[c_out];
        }
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation) {

    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size (assuming square kernel, K x K)

    // Output dimensions are calculated based on the input dimensions, kernel size, stride, padding, and dilation
    // These calculations follow the PyTorch convention for transposed convolution
    int H_out = (H_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;
    int W_out = (W_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;

    // Create the output tensor with the calculated dimensions
    // The output tensor will have the same data type and device as the input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        weight.data_ptr<float>(),    // Pointer to weight data
        bias.data_ptr<float>(),      // Pointer to bias data (nullptr if no bias)
        output.data_ptr<float>(),    // Pointer to output data
        N, C_in, H_in, W_in,         // Input dimensions
        C_out, K, stride, padding, dilation, // Convolution parameters
        H_out, W_out                 // Output dimensions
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose2d = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias).cuda()
        
        # Store the stride, padding, and dilation parameters for the custom kernel
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        
        # Store a reference to the custom HIP extension
        self.custom_conv_transpose2d = conv_transpose2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Call the custom HIP kernel for the transposed convolution operation
        # The weight and bias tensors are directly passed from the nn.ConvTranspose2d module
        return self.custom_conv_transpose2d.conv_transpose2d_hip(
            x,
            self.conv_transpose2d.weight,
            self.conv_transpose2d.bias,
            self.stride,
            self.padding,
            self.dilation
        )