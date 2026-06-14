import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_leaky_relu_multiply_leaky_relu_max_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Fused kernel for ConvTranspose3d, two LeakyReLU activations, element-wise multiplication by a learnable parameter,
// and MaxPool3d (with kernel_size=2, stride=2, padding=0).
// This kernel combines the following operations:
// 1. x = conv_transpose(x)
// 2. x = LeakyReLU(x)
// 3. x = x * multiplier
// 4. x = LeakyReLU(x)
// 5. x = max_pool(x) (where max_pool is MaxPool3d with kernel_size=2, stride=2, padding=0)
__global__ void fused_conv_transpose_leaky_relu_multiply_leaky_relu_max_kernel(
    const float* conv_transpose_out_ptr, // Output of ConvTranspose3d (input to first LeakyReLU)
    const float* multiplier_ptr,         // Learnable multiplier parameter
    float* out_ptr,                      // Final output after MaxPool3d
    int N, int C, int D_out, int H_out, int W_out,
    float negative_slope) {

    // Each thread processes one element in the final output tensor after MaxPool3d.
    // The dimensions D_out, H_out, W_out correspond to the spatial dimensions of the output
    // of MaxPool3d, which are half the dimensions of the input to MaxPool3d.
    int w_out = threadIdx.x % W_out;
    int h_out = (threadIdx.x / W_out) % H_out;
    int d_out = (threadIdx.x / (W_out * H_out)) % D_out;
    int c = (threadIdx.x / (W_out * H_out * D_out)) % C;
    int n = threadIdx.x / (W_out * H_out * D_out * C);

    if (n < N && c < C && d_out < D_out && h_out < H_out && w_out < W_out) {
        // Calculate the corresponding indices in the input tensor to MaxPool3d.
        // Since MaxPool3d with kernel_size=2, stride=2, padding=0 effectively downsamples by 2,
        // the input indices are simply d_out*2, h_out*2, w_out*2.
        int d_in_start = d_out * 2;
        int h_in_start = h_out * 2;
        int w_in_start = w_out * 2;

        float max_val = -FLT_MAX; // Initialize with a very small number

        // Iterate over the 2x2x2 window for MaxPool3d.
        // This loop effectively computes the maximum value in a 2x2x2 neighborhood.
        for (int d_offset = 0; d_offset < 2; ++d_offset) {
            for (int h_offset = 0; h_offset < 2; ++h_offset) {
                for (int w_offset = 0; w_offset < 2; ++w_offset) {
                    int d_in = d_in_start + d_offset;
                    int h_in = h_in_start + h_offset;
                    int w_in = w_in_start + w_offset;

                    // Calculate the index in the flattened tensor.
                    // The input to MaxPool3d is the output of the second LeakyReLU.
                    // The second LeakyReLU operates on the result of element-wise multiplication.
                    // The element-wise multiplication operates on the result of the first LeakyReLU.
                    // The first LeakyReLU operates on the output of ConvTranspose3d.
                    float val = conv_transpose_out_ptr[
                        n * C * D_out * H_out * W_out +
                        c * D_out * H_out * W_out +
                        d_out * H_out * W_out +
                        h_out * W_out +
                        w_out];

                    // Apply first LeakyReLU
                    val = (val > 0.0f) ? val : val * negative_slope;

                    // Element-wise multiplication by multiplier
                    // The multiplier has shape (C, 1, 1, 1), so it's indexed only by channel.
                    val = val * multiplier_ptr[c];

                    // Apply second LeakyReLU
                    val = (val > 0.0f) ? val : val * negative_slope;

                    max_val = fmaxf(max_val, val);
                }
            }
        }

        out_ptr[
            n * C * D_out * H_out * W_out +
            c * D_out * H_out * W_out +
            d_out * H_out * W_out +
            h_out * W_out +
            w_out] = max_val;
    }
}

torch::Tensor fused_conv_transpose_leaky_relu_multiply_leaky_relu_max_hip(
    torch::Tensor conv_transpose_out,
    torch::Tensor multiplier,
    float negative_slope) {

    // Ensure tensors are on the same device and are contiguous.
    // Contiguous memory layout simplifies indexing in the kernel.
    conv_transpose_out = conv_transpose_out.contiguous();
    multiplier = multiplier.contiguous();

    // Get dimensions of the input tensor to MaxPool3d (which is the output of the second LeakyReLU).
    // These dimensions are the same as the output of the element-wise multiplication.
    int N = conv_transpose_out.size(0);
    int C = conv_transpose_out.size(1);
    int D_out = conv_transpose_out.size(2);
    int H_out = conv_transpose_out.size(3);
    int W_out = conv_transpose_out.size(4);

    // Create an empty output tensor for MaxPool3d.
    // MaxPool3d with kernel_size=2, stride=2, padding=0 halves the spatial dimensions.
    auto out = torch::empty({N, C, D_out / 2, H_out / 2, W_out / 2}, conv_transpose_out.options());

    const int total_elements_out = N * C * D_out / 2 * H_out / 2 * W_out / 2;
    const int block_size = 256;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    fused_conv_transpose_leaky_relu_multiply_leaky_relu_max_kernel<<<num_blocks, block_size>>>(
        conv_transpose_out.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, D_out / 2, H_out / 2, W_out / 2,
        negative_slope);

    return out;
}
"""

fused_ops = load_inline(
    name="fused_conv_transpose_leaky_relu_multiply_leaky_relu_max",
    cpp_sources=conv_transpose_leaky_relu_multiply_leaky_relu_max_cpp_source,
    functions=["fused_conv_transpose_leaky_relu_multiply_leaky_relu_max_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, multiplier_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.negative_slope = 0.2 # Store the negative slope for the fused kernel
        self.fused_ops = fused_ops

    def forward(self, x):
        # Perform the transposed convolution operation.
        # This output will be processed by the fused kernel for the remaining operations.
        conv_transpose_out = self.conv_transpose(x)

        # Call the fused HIP kernel for:
        # 1. First LeakyReLU
        # 2. Element-wise multiplication by self.multiplier
        # 3. Second LeakyReLU
        # 4. MaxPool3d (with kernel_size=2, stride=2, padding=0)
        return self.fused_ops.fused_conv_transpose_leaky_relu_multiply_leaky_relu_max_hip(conv_transpose_out, self.multiplier, self.negative_slope)