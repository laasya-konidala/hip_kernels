import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void conv_transpose_relu_kernel(const float* input, float* output, int N, int C, int D, int H, int W,
                                           int kernel_size, int stride, int padding, int dilation) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int d_out = (idx / (W * H)) % D;
        int c_out = (idx / (W * H * D)) % C;
        int n_out = idx / (W * H * D * C);

        float sum = 0.0f;
        int kernel_volume = kernel_size * kernel_size * kernel_size;
        
        // Calculate input spatial coordinates (d_in, h_in, w_in) for the current output pixel (d_out, h_out, w_out)
        // Using the formula for transposed convolution output shape:
        // output_dim = (input_dim - 1) * stride - 2 * padding + (dilation * (kernel_size - 1)) + 1
        // Solving for input_dim: input_dim = (output_dim + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1
        
        for (int k_d = 0; k_d < kernel_size; ++k_d) {
            for (int k_h = 0; k_h < kernel_size; ++k_h) {
                for (int k_w = 0; k_w < kernel_size; ++k_w) {
                    int d_in = d_out - (k_d * dilation);
                    int h_in = h_out - (k_h * dilation);
                    int w_in = w_out - (k_w * dilation);

                    // Apply padding logic (assuming 'padding' is a scalar for simplicity)
                    d_in = d_in + padding;
                    h_in = h_in + padding;
                    w_in = w_in + padding;

                    // Check bounds for input tensor
                    if (d_in >= 0 && d_in < D && h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                        int input_idx = n_out * C * D * H * W +
                                         c_out * D * H * W +
                                         d_in * H * W +
                                         h_in * W +
                                         w_in;
                        sum += input[input_idx];
                    }
                }
            }
        }

        // Apply ReLU activation (max(0, sum))
        output[idx] = fmaxf(0.0f, sum / kernel_volume);
    }
}

torch::Tensor conv_transpose_relu_hip(torch::Tensor input, int kernel_size, int stride, int padding, int dilation) {
    // Ensure input is on CUDA device
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32.");

    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Calculate output dimensions for transposed convolution
    // Using the formula: output_dim = (input_dim - 1) * stride - 2 * padding + (dilation * (kernel_size - 1)) + 1
    int D_out = (D - 1) * stride - 2 * padding + (dilation * (kernel_size - 1)) + 1;
    int H_out = (H - 1) * stride - 2 * padding + (dilation * (kernel_size - 1)) + 1;
    int W_out = (W - 1) * stride - 2 * padding + (dilation * (kernel_size - 1)) + 1;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_elements = N * C * D_out * H_out * W_out;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_transpose_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_out, H_out, W_out,
        kernel_size, stride, padding, dilation
    );

    return output;
}
"""

conv_transpose_relu = load_inline(
    name="conv_transpose_relu",
    cpp_sources=conv_transpose_relu_cpp_source,
    functions=["conv_transpose_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a transposed 3D convolution, applies ReLU, and then applies group normalization."""
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super(ModelNew, self).__init__()
        # Initialize ConvTranspose3d and move it to CUDA
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias).cuda()
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels)
        
        # Store the loaded inline extension
        self.conv_transpose_relu = conv_transpose_relu

    def forward(self, x):
        # Ensure input is on CUDA device
        if not x.is_cuda:
            x = x.cuda()

        # Perform transposed convolution and ReLU activation using the custom HIP kernel
        x = self.conv_transpose_relu.conv_transpose_relu_hip(x, self.conv_transpose.kernel_size[0], 
                                                            self.conv_transpose.stride[0], 
                                                            self.conv_transpose.padding[0], 
                                                            self.conv_transpose.dilation[0])
        
        # Apply GroupNorm
        x = self.group_norm(x)
        return x