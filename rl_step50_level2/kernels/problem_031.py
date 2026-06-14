import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_min_add_multiply_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void conv2d_min_add_multiply_kernel(
    const float* input,
    const float* conv_weights,
    const float* conv_bias,
    float constant_value,
    float scaling_factor,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P) {

    // Calculate global index for the current output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out
        int w_out = idx % ((W_in - K + 2 * P) / S);
        int h_out = (idx / ((W_in - K + 2 * P) / S)) % ((H_in - K + 2 * P) / S);
        int c_out = (idx / ((W_in - K + 2 * P) / S) / ((H_in - K + 2 * P) / S)) % C_out;
        int n = idx / (C_out * ((H_in - K + 2 * P) / S) * ((W_in - K + 2 * P) / S));

        // Initialize accumulator for the convolution output
        float conv_out_val = 0.0f;

        // Perform the convolution for the current output channel
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int k_h = 0; k_h < K; ++k_h) {
                for (int k_w = 0; k_w < K; ++k_w) {
                    int h_in = h_out * S + k_h - P;
                    int w_in = w_out * S + k_w - P;

                    // Check bounds for input
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        // Calculate linear index for input (NCHW format)
                        int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                        // Calculate linear index for weights (C_out, C_in, K, K) format
                        int weight_idx = c_out * C_in * K * K + c_in * K * K + k_h * K + k_w;
                        conv_out_val += input[input_idx] * conv_weights[weight_idx];
                    }
                }
            }
        }

        // Add bias (broadcasted across spatial and batch dimensions)
        conv_out_val += conv_bias[c_out];

        // Apply min with constant_value
        conv_out_val = (conv_out_val < constant_value) ? conv_out_val : constant_value;

        // Apply multiplication by scaling_factor
        conv_out_val = conv_out_val * scaling_factor;

        // Store the final result
        // Calculate linear index for output (NCHW format)
        int output_idx = n * C_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S +
                         c_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S +
                         h_out * (W_in - K + 2 * P) / S + w_out;
        output[output_idx] = conv_out_val;
    }
}

torch::Tensor conv2d_min_add_multiply_hip(
    torch::Tensor input,
    torch::Tensor conv_weights,
    torch::Tensor conv_bias,
    float constant_value,
    float scaling_factor,
    int kernel_size,
    int stride,
    int padding) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    conv_weights = conv_weights.contiguous();
    conv_bias = conv_bias.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = conv_weights.size(0); // Number of output channels for the convolution
    int K = kernel_size;              // Kernel size (assuming square kernel)
    int S = stride;                   // Stride
    int P = padding;                  // Padding

    // Create output tensor with the correct shape and options (dtype, device) as input
    // Output shape for a 2D convolution: (N, C_out, H_out, W_out)
    // H_out = (H_in - K + 2*P) / S + 1
    // W_out = (W_in - K + 2*P) / S + 1
    int H_out = (H_in - K + 2 * P) / S + 1;
    int W_out = (W_in - K + 2 * P) / S + 1;
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_output_elements = N * C_out * H_out * W_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    conv2d_min_add_multiply_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        conv_weights.data_ptr<float>(),
        conv_bias.data_ptr<float>(),
        constant_value,
        scaling_factor,
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, S, P);

    return output;
}
"""

conv2d_min_add_multiply = load_inline(
    name="conv2d_min_add_multiply",
    cpp_sources=conv2d_min_add_multiply_cpp_source,
    functions=["conv2d_min_add_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, constant_value, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.constant_value = constant_value
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor
        self.conv2d_min_add_multiply = conv2d_min_add_multiply

    def forward(self, x):
        # The custom kernel expects the weights and bias of the convolution layer
        # as separate arguments. We need to extract these from the nn.Conv2d module.
        conv_weights = self.conv.weight
        conv_bias = self.conv.bias

        # Call the custom HIP kernel for the entire sequence of operations:
        # conv(x) -> min(., constant_value) -> add(bias) -> multiply(scaling_factor)
        # Note: The bias and scaling_factor are applied element-wise after the min operation.
        return self.conv2d_min_add_multiply.conv2d_min_add_multiply_hip(
            x,
            conv_weights,
            conv_bias,
            self.constant_value,
            self.scaling_factor,
            self.conv.kernel_size[0], # Assuming square kernel
            self.conv.stride[0],      # Assuming square stride
            self.conv.padding[0]      # Assuming square padding
        )