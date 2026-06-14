import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For floorf

// Fused 3D convolution kernel for square inputs and square kernels.
// This kernel performs the standard 3D convolution operation:
// out[n, c_out, d_out, h_out, w_out] = sum_k(sum_c_in(input[n, c_in, d_in, h_in, w_in] *
//                                                   weight[c_out, c_in, k_d, k_h, k_w]))
// where the spatial dimensions are determined by stride, padding, and dilation.
__global__ void conv3d_fused_kernel(const float* input, const float* weight, float* output,
                                   int N, int C_in, int D_in, int H_in, int W_in,
                                   int C_out, int K_d, int K_h, int K_w,
                                   int D_out, int H_out, int W_out,
                                   int stride_d, int stride_h, int stride_w,
                                   int padding_d, int padding_h, int padding_w,
                                   int dilation_d, int dilation_h, int dilation_w) {
    int n_idx = blockIdx.x;

    if (n_idx < N) {
        for (int c_out_idx = 0; c_out_idx < C_out; ++c_out_idx) {
            for (int d_out_idx = 0; d_out_idx < D_out; ++d_out_idx) {
                for (int h_out_idx = 0; h_out_idx < H_out; ++h_out_idx) {
                    for (int w_out_idx = 0; w_out_idx < W_out; ++w_out_idx) {
                        float sum = 0.0f;
                        for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                            for (int k_d_idx = 0; k_d_idx < K_d; ++k_d_idx) {
                                for (int k_h_idx = 0; k_h_idx < K_h; ++k_h_idx) {
                                    for (int k_w_idx = 0; k_w_idx < K_w; ++k_w_idx) {
                                        int d_in_idx = d_out_idx * stride_d - padding_d + k_d_idx * dilation_d;
                                        int h_in_idx = h_out_idx * stride_h - padding_h + k_h_idx * dilation_h;
                                        int w_in_idx = w_out_idx * stride_w - padding_w + k_w_idx * dilation_w;

                                        if (d_in_idx >= 0 && d_in_idx < D_in &&
                                            h_in_idx >= 0 && h_in_idx < H_in &&
                                            w_in_idx >= 0 && w_in_idx < W_in) {
                                            int input_flat_idx = n_idx * C_in * D_in * H_in * W_in +
                                                                c_in_idx * D_in * H_in * W_in +
                                                                d_in_idx * H_in * W_in +
                                                                h_in_idx * W_in +
                                                                w_in_idx;

                                            int weight_flat_idx = c_out_idx * C_in * K_d * K_h * K_w +
                                                                 c_in_idx * K_d * K_h * K_w +
                                                                 k_d_idx * K_h * K_w +
                                                                 k_h_idx * K_w +
                                                                 k_w_idx;

                                            sum += input[input_flat_idx] * weight[weight_flat_idx];
                                        }
                                    }
                                }
                            }
                        }
                        int output_flat_idx = n_idx * C_out * D_out * H_out * W_out +
                                              c_out_idx * D_out * H_out * W_out +
                                              d_out_idx * H_out * W_out +
                                              h_out_idx * W_out +
                                              w_out_idx;
                        output[output_flat_idx] = sum;
                    }
                }
            }
        }
    }
}

// Helper function to calculate output dimensions based on input parameters.
std::vector<int> calculate_output_shape(int N, int C_in, int D_in, int H_in, int W_in,
                                         int C_out, int K_d, int K_h, int K_w,
                                         int stride_d, int stride_h, int stride_w,
                                         int padding_d, int padding_h, int padding_w,
                                         int dilation_d, int dilation_h, int dilation_w) {
    int D_out = std::floor((D_in + 2 * padding_d - dilation_d * (K_d - 1) - 1) / (float)stride_d) + 1;
    int H_out = std::floor((H_in + 2 * padding_h - dilation_h * (K_h - 1) - 1) / (float)stride_h) + 1;
    int W_out = std::floor((W_in + 2 * padding_w - dilation_w * (K_w - 1) - 1) / (float)stride_w) + 1;
    return {N, C_out, D_out, H_out, W_out};
}

torch::Tensor conv3d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride_d, int stride_h, int stride_w,
                         int padding_d, int padding_h, int padding_w,
                         int dilation_d, int dilation_h, int dilation_w) {
    // Ensure tensors are on the same device and are contiguous.
    // Contiguous memory layout simplifies indexing in the kernel.
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors.
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    // Calculate output dimensions using the helper function.
    auto output_shape = calculate_output_shape(N, C_in, D_in, H_in, W_in,
                                               C_out, K_d, K_h, K_w,
                                               stride_d, stride_h, stride_w,
                                               padding_d, padding_h, padding_w,
                                               dilation_d, dilation_h, dilation_w);
    int D_out = output_shape[2];
    int H_out = output_shape[3];
    int W_out = output_shape[4];

    // Create the output tensor on the same device as input.
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch.
    const int block_size = 256; // A common block size, adjust for optimal performance.
    const int num_blocks = N;   // Launch one block per batch element.

    // Launch the HIP kernel.
    hipLaunchKernelGGL(conv3d_fused_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, K_d, K_h, K_w,
                       D_out, H_out, W_out,
                       stride_d, stride_h, stride_w,
                       padding_d, padding_h, padding_w,
                       dilation_d, dilation_h, dilation_w);

    return output;
}
"""

conv3d = load_inline(
    name="conv3d",
    cpp_sources=conv3d_cpp_source,
    functions=["conv3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the convolution.
        # The custom kernel does not support groups != 1 or bias.
        if groups != 1:
            raise ValueError("Custom HIP kernel only supports groups=1.")
        if bias:
            raise ValueError("Custom HIP kernel does not support bias.")
        
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP convolution function.
        return conv3d.conv3d_hip(x, self.weight, self.stride, self.stride, self.stride,
                                self.padding, self.padding, self.padding,
                                self.dilation, self.dilation, self.dilation)