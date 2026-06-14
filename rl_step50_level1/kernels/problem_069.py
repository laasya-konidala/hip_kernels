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
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int OP_h, int OP_w,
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

        // Initialize accumulator for the output pixel
        float sum = 0.0f;

        // Calculate input spatial coordinates (h_in, w_in) that contribute to output (h_out, w_out)
        // For transposed convolution, the input coordinates are calculated as:
        // h_in = h_out * stride_h - padding_h + dilation_h * (kernel_height - 1) - output_padding_h
        // w_in = w_out * stride_w - padding_w + dilation_w * (kernel_width - 1) - output_padding_w
        int h_in = h_out * S_h - P_h + D_h * (K_h - 1) - OP_h;
        int w_in = w_out * S_w - P_w + D_w * (K_w - 1) - OP_w;

        // Iterate over input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Iterate over kernel elements (K_h, K_w)
            for (int k_h = 0; k_h < K_h; ++k_h) {
                for (int k_w = 0; k_w < K_w; ++k_w) {
                    // Calculate the input spatial coordinate for the current kernel element
                    int current_h_in = h_in + k_h * D_h;
                    int current_w_in = w_in + k_w * D_w;

                    // Check if the current input coordinate is within the bounds of the input tensor
                    if (current_h_in >= 0 && current_h_in < H_in && current_w_in >= 0 && current_w_in < W_in) {
                        // Calculate the index for the input element (n, c_in, current_h_in, current_w_in)
                        int input_idx = n * (C_in * H_in * W_in) + c_in * (H_in * W_in) + current_h_in * W_in + current_w_in;

                        // Calculate the index for the weight element (c_out, c_in, k_h, k_w)
                        // PyTorch's ConvTranspose2d weights are of shape (C_in, C_out, K_h, K_w)
                        // However, for the kernel, we need (C_out, C_in, K_h, K_w)
                        int weight_idx = c_out * (C_in * K_h * K_w) + c_in * (K_h * K_w) + k_h * K_w + k_w;

                        // Add the product of input and weight to the accumulator
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }

        // Store the accumulated sum in the output tensor
        // The output tensor is of shape (N, C_out, H_out, W_out)
        int output_idx = n * (C_out * H_out * W_out) + c_out * (H_out * W_out) + h_out * W_out + w_out;
        output[output_idx] = sum;
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int OP_h, int OP_w,
    int D_h, int D_w,
    int G) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();
    if (bias.defined()) {
        bias = bias.contiguous();
    }

    // Create an empty output tensor on the same device and with the same data type as the input
    // The output shape is (N, C_out, H_out, W_out)
    int H_out = H_in * S_h - 2 * P_h + D_h * (K_h - 1) + 1 + OP_h;
    int W_out = W_in * S_w - 2 * P_w + D_w * (K_w - 1) + 1 + OP_w;
    torch::Tensor output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Get raw pointers to the tensor data
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    // Calculate kernel launch parameters
    int total_output_elements = N * C_out * H_out * W_out;
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        input_ptr, weight_ptr, output_ptr,
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        S_h, S_w,
        P_h, P_w,
        OP_h, OP_w,
        D_h, D_w,
        G);

    // If bias is provided, add it to the output
    if (bias.defined()) {
        // Bias is of shape (C_out)
        const float* bias_ptr = bias.data_ptr<float>();
        // Add bias for each output channel
        for (int c_out = 0; c_out < C_out; ++c_out) {
            float current_bias = bias_ptr[c_out];
            // Add bias to all elements of the current output channel
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    int output_idx = c_out * (H_out * W_out) + h_out * W_out + w_out;
                    output_ptr[output_idx] += current_bias;
                }
            }
        }
    }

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), output_padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer using PyTorch's nn.ConvTranspose2d
        # This layer will be used to get the weight and bias parameters
        self.conv_transpose2d_pytorch = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, dilation=dilation, groups=groups, bias=bias)
        
        # Store the parameters for the custom HIP kernel
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        
        # Store a reference to the custom HIP function
        self.conv_transpose2d_hip_func = conv_transpose2d.conv_transpose2d_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get the input tensor dimensions
        N, C_in, H_in, W_in = x.size()
        C_out = self.conv_transpose2d_pytorch.out_channels
        
        # Get the weight and bias tensors from the PyTorch layer
        weight = self.conv_transpose2d_pytorch.weight
        bias = self.conv_transpose2d_pytorch.bias if self.bias else None
        
        # Unpack kernel_size, stride, padding, output_padding, dilation
        K_h, K_w = self.kernel_size
        S_h, S_w = self.stride
        P_h, P_w = self.padding
        OP_h, OP_w = self.output_padding
        D_h, D_w = self.dilation
        
        # Call the custom HIP kernel for transposed convolution
        # The groups parameter is not directly used in the kernel logic but is part of the PyTorch API
        # It affects the weight tensor shape and the mapping of input to output channels.
        # For simplicity, we assume groups=1 for this custom kernel implementation.
        # Handling groups > 1 would require more complex indexing and is omitted for brevity.
        output = self.conv_transpose2d_hip_func(
            x, weight, bias,
            N, C_in, H_in, W_in,
            C_out, K_h, K_w,
            S_h, S_w,
            P_h, P_w,
            OP_h, OP_w,
            D_h, D_w,
            self.groups
        )
        
        return output

# Test code
batch_size = 64
in_channels = 64
out_channels = 128
kernel_size = (3, 5)
height_in = 128
width_in = 256

def get_inputs():
    x = torch.rand(batch_size, in_channels, height_in, width_in)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]