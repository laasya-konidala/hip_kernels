import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_min_sum_gelu_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff

// GELU approximation using erf
__device__ float gelu_approx(float x) {
    return 0.5f * x * (1.0f + erff(x / sqrtf(2.0f)));
}

__global__ void conv_transpose_min_sum_gelu_add_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int H_in, int W_in, int C_out, int K, int S, int P, int OP) {

    int n_idx = blockIdx.x;
    int total_batches = N;

    if (n_idx < total_batches) {
        // Each thread processes one batch
        for (int c_out_idx = 0; c_out_idx < C_out; ++c_out_idx) {
            float min_val = FLT_MAX; // Initialize with max float value

            // ConvTranspose2d calculation for a specific output channel
            for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                for (int h_out_idx = 0; h_out_idx < H_in * S - P + OP; ++h_out_idx) {
                    for (int w_out_idx = 0; w_out_idx < W_in * S - P + OP; ++w_out_idx) {
                        float sum = 0.0f;
                        for (int k_h = 0; k_h < K; ++k_h) {
                            for (int k_w = 0; k_w < K; ++k_w) {
                                int h_in_idx = h_out_idx * S - OP + k_h - P;
                                int w_in_idx = w_out_idx * S - OP + k_w - P;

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

                        // Update min_val for the current output channel
                        min_val = fminf(min_val, sum);
                    }
                }
            }

            // Sum along height dimension (which is now 1 due to previous sum)
            float sum_val = min_val; // Since height dimension is reduced to 1, sum is just the remaining value

            // GELU activation
            float gelu_val = gelu_approx(sum_val);

            // Add bias
            int bias_idx = c_out_idx; // Bias is (C_out, 1, 1)
            output[n_idx * C_out + c_out_idx] = gelu_val + bias[bias_idx];
        }
    }
}

torch::Tensor conv_transpose_min_sum_gelu_add_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size
    int S = weight.stride(2); // Stride
    int P = weight.padding(0); // Padding
    int OP = weight.output_padding(0); // Output padding

    // Calculate output spatial dimensions for ConvTranspose2d
    int H_out = H_in * S - P + OP;
    int W_out = W_in * S - P + OP;

    // Create an empty output tensor on the same device as input
    auto output = torch::empty({N, C_out, 1, 1}, input.options());

    const int block_size = 256;
    const int num_blocks = N;

    conv_transpose_min_sum_gelu_add_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, K, S, P, OP);

    return output;
}
"""

conv_transpose_min_sum_gelu_add = load_inline(
    name="conv_transpose_min_sum_gelu_add",
    cpp_sources=conv_transpose_min_sum_gelu_add_cpp_source,
    functions=["conv_transpose_min_sum_gelu_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.conv_transpose_min_sum_gelu_add = conv_transpose_min_sum_gelu_add

    def forward(self, x):
        # Extract weights and bias from the nn.ConvTranspose2d layer
        weight = self.conv_transpose.weight
        bias = self.bias.view(-1) # Flatten bias to (C_out,)
        
        # Call the fused HIP kernel
        return self.conv_transpose_min_sum_gelu_add.conv_transpose_min_sum_gelu_add_hip(x, weight, bias)