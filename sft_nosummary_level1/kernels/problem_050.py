import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf debugging, remove in production

// Strided convolution kernel for 2D inputs
__global__ void conv2d_kernel(
    const float* input, int N, int C_in, int H_in, int W_in,
    const float* weight, int C_out, int C_in_k, int K_h, int K_w,
    float* output, int N_out, int C_out_k, int H_out, int W_out,
    int stride_h, int stride_w, int padding_h, int padding_w) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N_out && c_out_idx < C_out_k) {
        // Calculate output spatial coordinates
        int h_out_start = n_idx * H_out + c_out_idx;
        int w_out_start = h_out_start * W_out;

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                int h_out_global = h_out * stride_h - padding_h;
                int w_out_global = w_out * stride_w - padding_w;

                // Input channel loop (C_in)
                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    // Kernel spatial loop (K_h, K_w)
                    for (int k_h = 0; k_h < K_h; ++k_h) {
                        for (int k_w = 0; k_w < K_w; ++k_w) {
                            int h_in = h_out_global + k_h;
                            int w_in = w_out_global + k_w;

                            // Check bounds for input
                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                // Calculate global input index: N * (C_in * H_in * W_in) + C_in * (H_in * W_in) + H_in * W_in + W_in
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in_idx * H_in * W_in +
                                                h_in * W_in + w_in;

                                // Calculate global weight index: C_out * (C_in * K_h * K_w) + C_in * (K_h * K_w) + K_h * K_w
                                int weight_idx = c_out_idx * C_in_k * K_h * K_w +
                                                 c_in_idx * K_h * K_w +
                                                 k_h * K_w;

                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                output[w_out_start + w_out] = sum;
            }
        }
    }
}

torch::Tensor conv2d_hip(torch::Tensor input, torch::Tensor weight, int stride_h, int stride_w, int padding_h, int padding_w) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int C_in_k = weight.size(1);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Validate dimensions
    if (C_in != C_in_k) {
        AT_ERROR("Input channels (C_in) must match weight input channels (C_in_k)");
    }

    // Calculate output dimensions using PyTorch's formula
    int H_out = (H_in + 2 * padding_h - K_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - K_w) / stride_w + 1;

    // Create output tensor on the same device as input
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 256; // Threads per block
    const int block_size_y = 1;   // Threads per block

    dim3 blocks(H_out * W_out, C_out); // Grid dimensions
    dim3 threads(block_size_x, block_size_y); // Block dimensions

    // Launch the HIP kernel
    conv2d_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), N, C_in, H_in, W_in,
        weight.data_ptr<float>(), C_out, C_in_k, K_h, K_w,
        output.data_ptr<float>(), N, C_out, H_out, W_out,
        stride_h, stride_w, padding_h, padding_w
    );

    return output;
}
"""

conv2d = load_inline(
    name="conv2d",
    cpp_sources=conv2d_cpp_source,
    functions=["conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2).cuda()
        
        # Store the custom HIP function
        self.custom_conv2d = conv2d

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Extract parameters from the convolution layer
        weight = self.conv1.weight
        bias = self.conv1.bias
        stride = self.conv1.stride
        padding = self.conv1.padding
        dilation = self.conv1.dilation
        groups = self.conv1.groups

        # Validate that the convolution layer is not using unsupported features
        if bias is not None {
            AT_ERROR("Custom HIP kernel does not support bias. Please handle bias separately.");
        }
        if dilation != (1, 1) {
            AT_ERROR("Custom HIP kernel does not support dilation other than (1, 1).");
        }
        if groups != 1 {
            AT_ERROR("Custom HIP kernel does not support groups other than 1.");
        }

        # Call the custom HIP convolution function
        x = self.custom_conv2d.conv2d_hip(x, weight, stride[0], stride[1], padding[0], padding[1])
        
        return x