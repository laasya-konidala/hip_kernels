import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_max_max_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

// Kernel for 3D Max Pooling with kernel_size=2, stride=2 (which is equivalent to nn.MaxPool3d(kernel_size=2))
// This kernel takes an input tensor of shape (N, C, D, H, W) and produces an output tensor of shape (N, C, D/2, H/2, W/2).
// Each thread computes one element of the output tensor.
__global__ void max_pool3d_kernel_2x2x2(const float* input, float* output,
                                         int N, int C, int D_in, int H_in, int W_in) {
    // Calculate global index for the output tensor
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;
    int c = blockIdx.w * blockDim.w + threadIdx.w;
    int n = blockIdx.v * blockDim.v + threadIdx.v;

    // Check bounds for output tensor
    if (n < N && c < C && d_out < D_in / 2 && h_out < H_in / 2 && w_out < W_in / 2) {
        float max_val = -FLT_MAX; // Initialize with a very small float value

        // Iterate over the 2x2x2 window in the input tensor
        for (int dd = 0; dd < 2; ++dd) {
            for (int hh = 0; hh < 2; ++hh) {
                for (int ww = 0; ww < 2; ++ww) {
                    // Calculate index for the input tensor
                    int w_in = w_out * 2 + ww;
                    int h_in = h_out * 2 + hh;
                    int d_in = d_out * 2 + dd;

                    // Check bounds for input tensor (though stride=2 usually guarantees these are within bounds)
                    if (d_in < D_in && h_in < H_in && w_in < W_in) {
                        // Calculate linear index for input and output
                        int input_idx = n * (C * D_in * H_in * W_in) + c * (D_in * H_in * W_in) +
                                         d_in * (H_in * W_in) + h_in * W_in + w_in;
                        max_val = fmaxf(max_val, input[input_idx]);
                    }
                }
            }
        }
        // Calculate linear index for output
        int output_idx = n * (C * (D_in / 2) * (H_in / 2) * (W_in / 2)) + c * ((D_in / 2) * (H_in / 2) * (W_in / 2)) +
                         d_out * ((H_in / 2) * (W_in / 2)) + h_out * (W_in / 2) + w_out;
        output[output_idx] = max_val;
    }
}

// Kernel for 3D Max Pooling with kernel_size=3, stride=3 (which is equivalent to nn.MaxPool3d(kernel_size=3))
// This kernel takes an input tensor of shape (N, C, D, H, W) and produces an output tensor of shape (N, C, D/3, H/3, W/3).
// Each thread computes one element of the output tensor.
__global__ void max_pool3d_kernel_3x3x3(const float* input, float* output,
                                         int N, int C, int D_in, int H_in, int W_in) {
    // Calculate global index for the output tensor
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;
    int c = blockIdx.w * blockDim.w + threadIdx.w;
    int n = blockIdx.v * blockDim.v + threadIdx.v;

    // Check bounds for output tensor
    if (n < N && c < C && d_out < D_in / 3 && h_out < H_in / 3 && w_out < W_in / 3) {
        float max_val = -FLT_MAX; // Initialize with a very small float value

        // Iterate over the 3x3x3 window in the input tensor
        for (int dd = 0; dd < 3; ++dd) {
            for (int hh = 0; hh < 3; ++hh) {
                for (int ww = 0; ww < 3; ++ww) {
                    // Calculate index for the input tensor
                    int w_in = w_out * 3 + ww;
                    int h_in = h_out * 3 + hh;
                    int d_in = d_out * 3 + dd;

                    // Check bounds for input tensor (though stride=3 usually guarantees these are within bounds)
                    if (d_in < D_in && h_in < H_in && w_in < W_in) {
                        // Calculate linear index for input and output
                        int input_idx = n * (C * D_in * H_in * W_in) + c * (D_in * H_in * W_in) +
                                         d_in * (H_in * W_in) + h_in * W_in + w_in;
                        max_val = fmaxf(max_val, input[input_idx]);
                    }
                }
            }
        }
        // Calculate linear index for output
        int output_idx = n * (C * (D_in / 3) * (H_in / 3) * (W_in / 3)) + c * ((D_in / 3) * (H_in / 3) * (W_in / 3)) +
                         d_out * ((H_in / 3) * (W_in / 3)) + h_out * (W_in / 3) + w_out;
        output[output_idx] = max_val;
    }
}

// Kernel for summing along dimension 1 (channels) with keepdim=True.
// This kernel takes an input tensor of shape (N, C, D, H, W) and produces an output tensor of shape (N, 1, D, H, W).
// Each thread computes one element of the output tensor.
__global__ void sum_dim1_kernel(const float* input, float* output,
                                int N, int C, int D, int H, int W) {
    // Calculate global index for the output tensor
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    int h = blockIdx.y * blockDim.y + threadIdx.y;
    int d = blockIdx.z * blockDim.z + threadIdx.z;
    int n = blockIdx.w * blockDim.w + threadIdx.w;

    // Check bounds for output tensor
    if (n < N && d < D && h < H && w < W) {
        float sum_val = 0.0f;

        // Iterate over the channels dimension
        for (int c = 0; c < C; ++c) {
            // Calculate linear index for input
            int input_idx = n * (C * D * H * W) + c * (D * H * W) + d * (H * W) + h * W + w;
            sum_val += input[input_idx];
        }
        // Calculate linear index for output
        int output_idx = n * (D * H * W) + d * (H * W) + h * W + w;
        output[output_idx] = sum_val;
    }
}

// PyTorch wrapper for the first max_pool3d_kernel_2x2x2
torch::Tensor max_pool3d_hip_2x2x2(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    input = input.contiguous().cuda();
    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Create output tensor with shape (N, C, D_in/2, H_in/2, W_in/2)
    auto output = torch::zeros({N, C, D_in / 2, H_in / 2, W_in / 2}, input.options());

    // Define block and grid dimensions for kernel launch
    // Each thread processes one element of the output tensor
    dim3 block(4, 4, 4, 4); // 4x4x4x4 = 256 threads per block (N, C, D, H, W)
    dim3 grid(
        (W_in / 2 + block.x - 1) / block.x, // W_out
        (H_in / 2 + block.y - 1) / block.y, // H_out
        (D_in / 2 + block.z - 1) / block.z, // D_out
        C,                                  // C
        N                                   // N
    );

    // Launch the HIP kernel
    max_pool3d_kernel_2x2x2<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in
    );

    return output;
}

// PyTorch wrapper for the second max_pool3d_kernel_3x3x3
torch::Tensor max_pool3d_hip_3x3x3(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    input = input.contiguous().cuda();
    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Create output tensor with shape (N, C, D_in/3, H_in/3, W_in/3)
    auto output = torch::zeros({N, C, D_in / 3, H_in / 3, W_in / 3}, input.options());

    // Define block and grid dimensions for kernel launch
    // Each thread processes one element of the output tensor
    dim3 block(4, 4, 4, 4); // 4x4x4x4 = 256 threads per block (N, C, D, H, W)
    dim3 grid(
        (W_in / 3 + block.x - 1) / block.x, // W_out
        (H_in / 3 + block.y - 1) / block.y, // H_out
        (D_in / 3 + block.z - 1) / block.z, // D_out
        C,                                  // C
        N                                   // N
    );

    // Launch the HIP kernel
    max_pool3d_kernel_3x3x3<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D_in, H_in, W_in
    );

    return output;
}

// PyTorch wrapper for the sum_dim1_kernel
torch::Tensor sum_dim1_hip(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    input = input.contiguous().cuda();
    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create output tensor with shape (N, 1, D, H, W)
    auto output = torch::zeros({N, 1, D, H, W}, input.options());

    // Define block and grid dimensions for kernel launch
    // Each thread processes one element of the output tensor
    dim3 block(4, 4, 4); // 4x4x4 = 64 threads per block (D, H, W)
    dim3 grid(
        (W + block.x - 1) / block.x, // W
        (H + block.y - 1) / block.y, // H
        D,                           // D
        N                            // N
    );

    // Launch the HIP kernel
    sum_dim1_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

# Load the custom HIP kernels
conv_transpose_max_max_sum = load_inline(
    name="conv_transpose_max_max_sum",
    cpp_sources=conv_transpose_max_max_sum_cpp_source,
    functions=["max_pool3d_hip_2x2x2", "max_pool3d_hip_3x3x3", "sum_dim1_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a 3D transposed convolution, followed by two custom HIP max pooling layers and a custom HIP sum operation."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        
        # Store references to the custom HIP functions
        self.max_pool1_hip = conv_transpose_max_max_sum.max_pool3d_hip_2x2x2
        self.max_pool2_hip = conv_transpose_max_max_sum.max_pool3d_hip_3x3x3
        self.sum_dim1_hip = conv_transpose_max_max_sum.sum_dim1_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda