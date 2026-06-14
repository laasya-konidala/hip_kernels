import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_relu_hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

__global__ void conv_relu_hardswish_kernel(const float* input, const float* weight, float* output,
                                           int N, int C_in, int H_in, int W_in,
                                           int C_out, int K, int S, int P) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int H_out = (H_in + 2 * P - K) / S + 1;
        int W_out = (W_in + 2 * P - K) / S + 1;

        for (int h_out_idx = threadIdx.x; h_out_idx < H_out; h_out_idx += blockDim.x) {
            for (int w_out_idx = threadIdx.y; threadIdx.y < W_out; w_out_idx += blockDim.y) {
                float sum = 0.0f;
                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in_idx = h_out_idx * S - P + k_h;
                            int w_in_idx = w_out_idx * S - P + k_w;

                            if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in_idx * H_in * W_in +
                                                h_in_idx * W_in + w_in_idx;
                                int weight_idx = c_out_idx * C_in * K * K +
                                                 c_in_idx * K * K +
                                                 k_h * K + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }

                // Apply ReLU
                sum = fmaxf(0.0f, sum);

                // Apply HardSwish: x * torch.clamp((x + 3) / 6, 0, 1)
                // Since ReLU is already applied, sum is non-negative.
                // (sum + 3) / 6 will be between 0 and 1 for non-negative sum.
                float hardswish_val = sum * ((sum + 3.0f) / 6.0f);

                int output_idx = n_idx * C_out * H_out * W_out +
                                  c_out_idx * H_out * W_out +
                                  h_out_idx * W_out + w_out_idx;
                output[output_idx] = hardswish_val;
            }
        }
    }
}

torch::Tensor conv_relu_hardswish_hip(torch::Tensor input, torch::Tensor weight) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input and weight tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel
    int S = 1; // Stride
    int P = 0; // Padding

    // Calculate output dimensions based on PyTorch's default conv2d behavior
    int H_out = (H_in + 2 * P - K) / S + 1;
    int W_out = (W_in + 2 * P - K) / S + 1;

    // Create output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Threads per block for H dimension
    const int block_size_y = 16; // Threads per block for W dimension
    dim3 threads(block_size_x, block_size_y);
    dim3 blocks(N, C_out);

    conv_relu_hardswish_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, S, P
    );

    return output;
}
"""

conv_relu_hardswish = load_inline(
    name="conv_relu_hardswish",
    cpp_sources=conv_relu_hardswish_cpp_source,
    functions=["conv_relu_hardswish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Store the custom HIP function
        self.conv_relu_hardswish = conv_relu_hardswish

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Call the fused HIP kernel for convolution, ReLU, and HardSwish
        return self.conv_relu_hardswish.conv_relu_hardswish_hip(x, self.conv.weight)