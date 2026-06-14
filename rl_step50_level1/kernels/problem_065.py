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
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int groups) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in - 1) * stride_h + K_h - 2 * padding_h + output_padding_h + 1 *
                                (W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1;

    if (idx < total_output_elements) {
        // Map idx to output coordinates (n, c_out, h_out, w_out)
        int w_out = idx % ((W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1);
        int h_out = (idx / ((W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1)) % ((H_in - 1) * stride_h + K_h - 2 * padding_h + output_padding_h + 1);
        int c_out = (idx / (((W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1) * ((H_in - 1) * stride_h + K_h - 2 * padding_h + output_padding_h + 1))) % C_out;
        int n = idx / (C_out * ((W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1) * ((H_in - 1) * stride_h + K_h - 2 * padding_h + output_padding_h + 1));

        // Calculate input coordinates (h_in, w_in) that contribute to output (h_out, w_out)
        // For transposed convolution, the input coordinates are calculated by reversing the convolution operation.
        // h_in = (h_out - K_h + 2 * padding_h - output_padding_h) / stride_h
        // w_in = (w_out - K_w + 2 * padding_w - output_padding_w) / stride_w
        int h_in = (h_out - K_h + 2 * padding_h - output_padding_h) / stride_h;
        int w_in = (w_out - K_w + 2 * padding_w - output_padding_w) / stride_w;

        // Check if the calculated input coordinates are within the bounds of the input tensor
        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
            // Calculate the group index for the current output channel
            int group_idx = c_out / (C_out / groups);

            // Calculate the channel index within the group for the input tensor
            int c_in_group = c_out % (C_out / groups);

            // Calculate the global channel index for the input tensor
            int c_in = group_idx * (C_in / groups) + c_in_group;

            // Calculate the output element index
            int output_idx = n * (C_out * ((W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1) * ((H_in - 1) * stride_h + K_h - 2 * padding_h + output_padding_h + 1)) +
                             c_out * (((W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1) * ((H_in - 1) * stride_h + K_h - 2 * padding_h + output_padding_h + 1)) +
                             h_out * ((W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1) +
                             w_out;

            // Calculate the input element index
            int input_idx = n * (C_in * H_in * W_in) +
                            c_in * (H_in * W_in) +
                            h_in * W_in +
                            w_in;

            // Calculate the weight element index
            // For transposed convolution, the weight tensor is typically (C_in, C_out, K_h, K_w)
            // The weight element for (c_in, c_out, k_h, k_w) is accessed as:
            // weight_idx = c_in * (C_out * K_h * K_w) + c_out * (K_h * K_w) + k_h * K_w + k_w
            // Since we are performing a transposed convolution, we need to find the corresponding
            // weight element that would have been used for the forward convolution from (c_in, h_in, w_in) to (c_out, h_out, w_out).
            // The kernel coordinates (k_h, k_w) are calculated as:
            // k_h = h_out - h_in * stride_h
            // k_w = w_out - w_in * stride_w
            int k_h = h_out - h_in * stride_h;
            int k_w = w_out - w_in * stride_w;

            int weight_idx = c_in * (C_out * K_h * K_w) +
                             c_out * (K_h * K_w) +
                             k_h * K_w +
                             k_w;

            // Perform the convolution operation: output = input * weight
            output[output_idx] = input[input_idx] * weight[weight_idx];
        }
    }
}

torch::Tensor conv_transpose2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int output_padding_h, int output_padding_w,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(1);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Calculate output dimensions based on the transposed convolution formula
    int H_out = (H_in - 1) * stride_h + K_h - 2 * padding_h + output_padding_h + 1;
    int W_out = (W_in - 1) * stride_w + K_w - 2 * padding_w + output_padding_w + 1;

    // Create the output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        stride_h, stride_w,
        padding_h, padding_w,
        output_padding_h, output_padding_w,
        groups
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the transposed convolution
        # PyTorch's nn.ConvTranspose2d creates a weight tensor of shape (in_channels, out_channels, kernel_height, kernel_width)
        self.weight = nn.Parameter(torch.randn(in_channels, out_channels, kernel_size[0], kernel_size[1]))
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        # If bias is True, initialize a bias tensor of shape (out_channels)
        if self.bias:
            self.bias_param = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias_param = None
        self.conv_transpose2d = conv_transpose2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        # The weight tensor is (in_channels, out_channels, K_h, K_w)
        # We need to pass it as (out_channels, in_channels, K_h, K_w) to the kernel
        # PyTorch's nn.ConvTranspose2d expects weight as (in_channels, out_channels, K_h, K_w)
        # So, we need to permute it to (out_channels, in_channels, K_h, K_w) for our kernel
        weight_permuted = self.weight.permute(1, 0, 2, 3)
        output = self.conv_transpose2d.conv_transpose2d_hip(
            x,
            weight_permuted,
            self.stride,
            self.stride,
            self.padding,
            self.padding,
            self.output_padding,
            self.output_padding,
            self.groups
        )
        
        # If bias is enabled, add the bias tensor to the output
        if self.bias:
            # The bias tensor is (out_channels)
            # The output tensor is (N, C_out, H_out, W_out)
            # We need to broadcast the bias tensor across the spatial and batch dimensions
            # PyTorch's broadcasting rules allow us to add a (C_out) tensor to a (N, C_out, H_out, W_out) tensor
            output = output + self.bias_param.view(1, -1, 1, 1)
        
        return output

# Test code
batch_size = 8
in_channels = 64
out_channels = 64
kernel_size = (3, 7)  # larger asymmetric kernel
width = 512
height = 512

def get_inputs():
    x = torch.rand(batch_size, in_channels, height, width)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization