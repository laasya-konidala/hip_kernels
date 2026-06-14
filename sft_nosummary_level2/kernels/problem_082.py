import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_tanh_scaling_biasadd_max_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void conv_tanh_scaling_biasadd_max_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int H_in, int W_in, int C_out, int K, int S, int P, float scaling_factor) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int H_out = (H_in + 2 * P - K) / S + 1;
        int W_out = (W_in + 2 * P - K) / S + 1;

        for (int h_out_idx = threadIdx.x; h_out_idx < H_out; h_out_idx += blockDim.x) {
            for (int w_out_idx = threadIdx.y; w_out_idx < W_out; w_out_idx += blockDim.y) {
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

                // Apply Tanh activation
                sum = tanhf(sum);
                // Apply Scaling
                sum = sum * scaling_factor;
                // Add Bias
                int bias_idx = c_out_idx;
                sum = sum + bias[bias_idx];

                // Store result
                int output_idx = n_idx * C_out * H_out * W_out +
                                 c_out_idx * H_out * W_out +
                                 h_out_idx * W_out + w_out_idx;
                output[output_idx] = sum;
            }
        }
    }
}

__global__ void max_pool_kernel(
    const float* input, float* output,
    int N, int C, int H_in, int W_in, int H_out, int W_out, int K, int S) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        for (int h_out_idx = threadIdx.x; h_out_idx < H_out; h_out_idx += blockDim.x) {
            for (int w_out_idx = threadIdx.y; w_out_idx < W_out; w_out_idx += blockDim.y) {
                float max_val = -FLT_MAX;
                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_in_idx = h_out_idx * S + k_h;
                        int w_in_idx = w_out_idx * S + k_w;

                        if (h_in_idx < H_in && w_in_idx < W_in) {
                            int input_idx = n_idx * C * H_in * W_in +
                                            c_idx * H_in * W_in +
                                            h_in_idx * W_in + w_in_idx;
                            max_val = fmaxf(max_val, input[input_idx]);
                        }
                    }
                }
                // Store result
                int output_idx = n_idx * C * H_out * W_out +
                                 c_idx * H_out * W_out +
                                 h_out_idx * W_out + w_out_idx;
                output[output_idx] = max_val;
            }
        }
    }
}

torch::Tensor conv_tanh_scaling_biasadd_max_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor,
    int N, int C_in, int H_in, int W_in, int C_out, int K, int S, int P) {

    int H_out_conv = (H_in + 2 * P - K) / S + 1;
    int W_out_conv = (W_in + 2 * P - K) / S + 1;
    auto conv_output = torch::empty({N, C_out, H_out_conv, W_out_conv}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const int num_blocks_x = H_out_conv;
    const int num_blocks_y = W_out_conv;

    hipLaunchKernelGGL(conv_tanh_scaling_biasadd_max_kernel,
                       dim3(N, C_out),
                       dim3(block_size_x, block_size_y),
                       0, 0,
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       bias.data_ptr<float>(),
                       conv_output.data_ptr<float>(),
                       N, C_in, H_in, W_in, C_out, K, S, P, scaling_factor);

    // Max-pooling parameters
    int H_out_pool = (H_out_conv + K - 1) / K;
    int W_out_pool = (W_out_conv + K - 1) / K;
    auto max_pool_output = torch::empty({N, C_out, H_out_pool, W_out_pool}, input.options());

    hipLaunchKernelGGL(max_pool_kernel,
                       dim3(N, C_out),
                       dim3(block_size_x, block_size_y),
                       0, 0,
                       conv_output.data_ptr<float>(),
                       max_pool_output.data_ptr<float>(),
                       N, C_out, H_out_conv, W_out_conv, H_out_pool, W_out_pool, K, K);

    return max_pool_output;
}
"""

conv_tanh_scaling_biasadd_max = load_inline(
    name="conv_tanh_scaling_biasadd_max",
    cpp_sources=conv_tanh_scaling_biasadd_max_cpp_source,
    functions=["conv_tanh_scaling_biasadd_max_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor
        self.pool_kernel_size = pool_kernel_size
        self.stride = 1
        self.padding = 0

        # Calculate padding to match PyTorch's default 'valid' convolution
        if kernel_size % 2 == 0:
            self.padding = kernel_size // 2 - 1
        else:
            self.padding = kernel_size // 2

        self.conv_tanh_scaling_biasadd_max = conv_tanh_scaling_biasadd_max

    def forward(self, x):
        N, C_in, H_in, W_in = x.size()
        C_out = self.conv_weight.size(0)
        K = self.conv_weight.size(2)
        S = self.stride
        P = self.padding

        return self.conv_tanh_scaling_biasadd_max.conv_tanh_scaling_biasadd_max_hip(
            x, self.conv_weight, self.bias, self.scaling_factor,
            N, C_in, H_in, W_in, C_out, K, S, P
        )