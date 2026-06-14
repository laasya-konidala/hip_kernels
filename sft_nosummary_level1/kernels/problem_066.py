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

// Helper function to calculate output dimensions
void calculate_output_dimensions(int N, int C_in, int D_in, int H_in, int W_in,
                                int C_out, int K_d, int K_h, int K_w,
                                int S_d, int S_h, int S_w,
                                int P_d, int P_h, int P_w,
                                int D_d, int D_h, int D_w,
                                int& D_out, int& H_out, int& W_out) {
    D_out = static_cast<int>(std::floor(static_cast<float>(D_in + 2 * P_d - D_d * (K_d - 1) - 1) / S_d)) + 1;
    H_out = static_cast<int>(std::floor(static_cast<float>(H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h)) + 1;
    W_out = static_cast<int>(std::floor(static_cast<float>(W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w)) + 1;
}

__global__ void conv3d_kernel(const float* input, const float* weight, float* output,
                             int N, int C_in, int D_in, int H_in, int W_in,
                             int C_out, int K_d, int K_h, int K_w,
                             int S_d, int S_h, int S_w,
                             int P_d, int P_h, int P_w,
                             int D_d, int D_h, int D_w) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int D_out, H_out, W_out;
        calculate_output_dimensions(N, C_in, D_in, H_in, W_in,
                                   C_out, K_d, K_h, K_w,
                                   S_d, S_h, S_w,
                                   P_d, P_h, P_w,
                                   D_d, D_h, D_w,
                                   D_out, H_out, W_out);

        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum = 0.0f;
                    for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                        for (int k_d = 0; k_d < K_d; ++k_d) {
                            for (int k_h = 0; k_h < K_h; ++k_h) {
                                for (int k_w = 0; k_w < K_w; ++k_w) {
                                    int d_in = d_out * S_d - P_d + k_d * D_d;
                                    int h_in = h_out * S_h - P_h + k_h * D_h;
                                    int w_in = w_out * S_w - P_w + k_w * D_w;

                                    if (d_in >= 0 && d_in < D_in &&
                                        h_in >= 0 && h_in < H_in &&
                                        w_in >= 0 && w_in < W_in) {
                                        int input_idx = n_idx * C_in * D_in * H_in * W_in +
                                                        c_in_idx * D_in * H_in * W_in +
                                                        d_in * H_in * W_in +
                                                        h_in * W_in +
                                                        w_in;
                                        int weight_idx = c_out_idx * C_in * K_d * K_h * K_w +
                                                         c_in_idx * K_d * K_h * K_w +
                                                         k_d * K_h * K_w +
                                                         k_h * K_w +
                                                         k_w;
                                        sum += input[input_idx] * weight[weight_idx];
                                    }
                                }
                            }
                        }
                    }
                    int output_idx = n_idx * C_out * D_out * H_out * W_out +
                                     c_out_idx * D_out * H_out * W_out +
                                     d_out * H_out * W_out +
                                     h_out * W_out +
                                     w_out;
                    output[output_idx] = sum;
                }
            }
        }
    }
}

torch::Tensor conv3d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride_d, int stride_h, int stride_w,
                         int padding_d, int padding_h, int padding_w,
                         int dilation_d, int dilation_h, int dilation_w) {
    // Basic checks for tensor properties
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(weight.is_floating_point(), "Weight tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight tensor must be float32");

    // Ensure input tensor is 5D (N, C_in, D_in, H_in, W_in)
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C_in, D_in, H_in, W_in)");
    // Ensure weight tensor is 5D (C_out, C_in, K_d, K_h, K_w)
    TORCH_CHECK(weight.dim() == 5, "Weight tensor must be 5-dimensional (C_out, C_in, K_d, K_h, K_w)");

    // Get dimensions from input and weight tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    // Calculate output dimensions using the helper function
    int D_out, H_out, W_out;
    calculate_output_dimensions(N, C_in, D_in, H_in, W_in,
                               C_out, K_d, K_h, K_w,
                               stride_d, stride_h, stride_w,
                               padding_d, padding_h, padding_w,
                               dilation_d, dilation_h, dilation_w,
                               D_out, H_out, W_out);

    // Create the output tensor on the GPU
    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 256; // A common block size, adjust for optimal performance
    const int block_size_y = 1;   // Process one (n_idx, c_out_idx) pair per thread

    dim3 blocks(D_out * H_out * W_out, C_out); // Grid dimensions
    dim3 threads(block_size_x, block_size_y); // Block dimensions

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv3d_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, K_d, K_h, K_w,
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor and move it to the GPU
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        self.weight = self.weight.cuda()

        # Store other parameters for the custom kernel
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

        # The custom kernel does not support groups != 1 or bias != False
        if self.groups != 1:
            raise NotImplementedError("Custom HIP kernel only supports groups=1")
        if self.bias:
            raise NotImplementedError("Custom HIP kernel does not support bias")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU
        if not x.is_cuda:
            x = x.cuda()

        # Call the custom HIP kernel for 3D convolution
        return conv3d.conv3d_hip(x, self.weight,
                                 self.stride[0], self.stride[1], self.stride[2],
                                 self.padding[0], self.padding[1], self.padding[2],
                                 self.dilation[0], self.dilation[1], self.dilation[2])