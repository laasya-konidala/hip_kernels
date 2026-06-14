import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose3d_square_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose3d_square_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int K, int S, int P, int OP, int G, int D_out, int H_out, int W_out) {

    // Calculate global index for the current output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * D_out * H_out * W_out;

    if (idx < total_output_elements) {
        // Decompose the linear output index 'idx' into its NCDHW components
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int d_out = (idx / (W_out * H_out)) % D_out;
        int c_out = (idx / (W_out * H_out * D_out)) % C_out;
        int n = idx / (W_out * H_out * D_out * C_out);

        // Stride for output channels (C_out)
        int stride_C_out = D_out * H_out * W_out;

        // Stride for input channels (C_in)
        int stride_C_in = D_in * H_in * W_in;

        // Stride for input depth (D_in)
        int stride_D_in = H_in * W_in;

        // Stride for input height (H_in)
        int stride_H_in = W_in;

        // Stride for input width (W_in)
        int stride_W_in = 1;

        // Stride for output depth (D_out)
        int stride_D_out = H_out * W_out;

        // Stride for output height (H_out)
        int stride_H_out = W_out;

        // Stride for output width (W_out)
        int stride_W_out = 1;

        // Calculate the starting index for the input tensor slice that corresponds to the current output element
        // This is based on the transposed convolution formula:
        // input_dim = output_dim - kernel_size + stride
        // For padding P, the effective input dimension is output_dim - padding
        // The starting index is then (output_dim - padding) * stride
        int d_in_start = (d_out - OP) * S;
        int h_in_start = (h_out - OP) * S;
        int w_in_start = (w_out - OP) * S;

        // Iterate over the input channels (C_in) for the current group
        // Each group processes C_in / G input channels and C_out / G output channels
        int c_in_group_start = (c_out / (C_out / G)) * (C_in / G);
        for (int c_in = c_in_group_start; c_in < c_in_group_start + (C_in / G); ++c_in) {
            // Calculate the linear index for the current input channel
            int input_idx_base = n * stride_C_in + c_in * stride_C_in;

            // Iterate over the kernel elements (K, K, K)
            for (int k_d = 0; k_d < K; ++k_d) {
                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        // Calculate the linear index for the current kernel element
                        // The kernel is indexed by (c_out, c_in, k_d, k_h, k_w)
                        int weight_idx_base = c_out * stride_C_out + c_in * stride_C_in + k_d * K * K * C_in + k_h * K * C_in + k_w * C_in;

                        // Calculate the input spatial coordinates for the current kernel element
                        int d_in = d_in_start + k_d;
                        int h_in = h_in_start + k_h;
                        int w_in = w_in_start + k_w;

                        // Check if the input spatial coordinates are within the bounds of the input tensor
                        if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            // Calculate the linear index for the input element
                            int input_idx = input_idx_base + d_in * stride_D_in + h_in * stride_H_in + w_in * stride_W_in;

                            // Calculate the linear index for the kernel element
                            int weight_idx = weight_idx_base;

                            // Perform the element-wise multiplication and accumulation
                            // output[n][c_out][d_out][h_out][w_out] += input[n][c_in][d_in][h_in][w_in] * weight[c_out][c_in][k_d][k_h][k_w]
                            atomicAdd(&output[idx], input[input_idx] * weight[weight_idx]);
                        }
                    }
                }
            }
        }
    }
}

torch::Tensor conv_transpose3d_square_hip(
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
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size (assuming square kernel, KxKxK)

    // Output dimensions are calculated based on the transposed convolution formula:
    // output_dim = input_dim * stride - 2 * padding + kernel_size + output_padding
    int D_out = D_in * stride - 2 * padding + K + output_padding;
    int H_out = H_in * stride - 2 * padding + K + output_padding;
    int W_out = W_in * stride - 2 * padding + K + output_padding;

    // Create the output tensor with the calculated dimensions
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    int total_output_elements = N * C_out * D_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose3d_square_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, K, stride, padding, output_padding, groups, D_out, H_out, W_out);

    return output;
}
"""

conv_transpose3d_square = load_inline(
    name="conv_transpose3d_square",
    cpp_sources=conv_transpose3d_square_kernel_source,
    functions=["conv_transpose3d_square_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the transposed convolution
        # The weight tensor has shape (out_channels, in_channels, kernel_size, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias
        self.conv_transpose3d_square = conv_transpose3d_square

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        # The weight tensor is passed as a parameter to the kernel
        return self.conv_transpose3d_square.conv_transpose3d_square_hip(
            x,
            self.weight,
            self.stride,
            self.padding,
            self.output_padding,
            self.groups
        )