import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int K_d, int K_h, int K_w,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int OP_d, int OP_h, int OP_w,
    int G) {

    // Calculate global index for the current output element
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;

    // Check bounds for output dimensions
    if (d_out < D_out && h_out < H_out && w_out < W_out) {
        // Iterate over input channels (groups)
        for (int g = 0; g < G; ++g) {
            // Iterate over output channels within the group
            for (int c_out = g; c_out < C_out; c_out += G) {
                float sum = 0.0f;
                // Iterate over kernel dimensions
                for (int k_d = 0; k_d < K_d; ++k_d) {
                    for (int k_h = 0; k_h < K_h; ++k_h) {
                        for (int k_w = 0; k_w < K_w; ++k_w) {
                            // Calculate input spatial coordinates
                            int d_in = d_out - OP_d + k_d;
                            int h_in = h_out - OP_h + k_h;
                            int w_in = w_out - OP_w + k_w;

                            // Apply padding
                            d_in = d_in - P_d;
                            h_in = h_in - P_h;
                            w_in = w_in - P_w;

                            // Check bounds for input dimensions
                            if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                // Calculate linear indices
                                int input_idx = d_in * (C_in * H_in * W_in) + h_in * (C_in * W_in) + w_in * C_in + g;
                                int weight_idx = k_d * (C_in * K_h * K_w) + k_h * (C_in * K_w) + k_w * C_in + g;
                                int output_idx = d_out * (C_out * H_out * W_out) + h_out * (C_out * W_out) + w_out * C_out + c_out;

                                // Accumulate the product
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                // Store the result in the output tensor
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv_transpose3d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int D_out, int H_out, int W_out,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int OP_d, int OP_h, int OP_w,
    int G) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(1) * G;
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    // Create output tensor with the specified dimensions
    torch::Tensor output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    dim3 block_size(8, 8, 8); // Example block size, can be tuned for performance
    dim3 grid_size(
        (W_out + block_size.x - 1) / block_size.x,
        (H_out + block_size.y - 1) / block_size.y,
        (D_out + block_size.z - 1) / block_size.z
    );

    // Launch the HIP kernel
    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        K_d, K_h, K_w,
        S_d, S_h, S_w,
        P_d, P_h, P_w,
        OP_d, OP_h, OP_w,
        G
    );

    // Add bias if provided
    if (bias.numel() > 0) {
        // Bias is (C_out, 1, 1, 1), so it needs to be broadcasted
        for (int c = 0; c < C_out; ++c) {
            output.select(1, c).add_(bias[c]);
        }
    }

    return output;
}
"""

conv_transpose3d = load_inline(
    name="conv_transpose3d",
    cpp_sources=conv_transpose3d_cpp_source,
    functions=["conv_transpose3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weight and bias tensors
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, *kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = nn.Parameter(torch.zeros(0)) # Empty tensor for bias if not used
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.conv_transpose3d = conv_transpose3d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get input dimensions
        N, C_in, D_in, H_in, W_in = x.size()
        # Get kernel dimensions
        K_d, K_h, K_w = self.kernel_size
        # Get stride, padding, and output padding
        S_d, S_h, S_w = self.stride
        P_d, P_h, P_w = self.padding
        OP_d, OP_h, OP_w = self.output_padding

        # Calculate output dimensions based on PyTorch's ConvTranspose3d formula
        D_out = (D_in - 1) * S_d - 2 * P_d + K_d + OP_d
        H_out = (H_in - 1) * S_h - 2 * P_h + K_h + OP_h
        W_out = (W_in - 1) * S_w - 2 * P_w + K_w + OP_w

        # Call the custom HIP kernel
        return self.conv_transpose3d.conv_transpose3d_hip(
            x,
            self.weight,
            self.bias,
            D_out, H_out, W_out,
            S_d, S_h, S_w,
            P_d, P_h, P_w,
            OP_d, OP_h, OP_w,
            self.groups
        )