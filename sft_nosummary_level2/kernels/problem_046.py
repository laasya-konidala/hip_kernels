import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_subtract_tanh_subtract_avgpool_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void conv_subtract_tanh_subtract_kernel(
    const float* input, const float* filter, float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P,
    float subtract1_value, float subtract2_value) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        int H_out = (H_in + 2 * P - K) / S + 1;
        int W_out = (W_in + 2 * P - K) / S + 1;

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                for (int c_in = 0; c_in < C_in; ++c_in) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in = h_out * S + k_h - P;
                            int w_in = w_out * S + k_w - P;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in * H_in * W_in +
                                                h_in * W_in + w_in;
                                int filter_idx = c_idx * C_in * K * K +
                                                 c_in * K * K +
                                                 k_h * K + k_w;
                                sum += input[input_idx] * filter[filter_idx];
                            }
                        }
                    }
                }

                int output_idx = n_idx * C_out * H_out * W_out +
                                 c_idx * H_out * W_out +
                                 h_out * W_out + w_out;
                output[output_idx] = sum - subtract1_value;
            }
        }
    }
}

__global__ void avgpool_kernel(
    const float* input, float* output,
    int N, int C, int H_in, int W_in,
    int K, int S, int P) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int H_out = (H_in + 2 * P - K) / S + 1;
        int W_out = (W_in + 2 * P - K) / S + 1;

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                int count = 0;
                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_in = h_out * S + k_h - P;
                        int w_in = w_out * S + k_w - P;

                        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            int input_idx = n_idx * C * H_in * W_in +
                                            c_idx * H_in * W_in +
                                            h_in * W_in + w_in;
                            sum += input[input_idx];
                            count++;
                        }
                    }
                }

                int output_idx = n_idx * C * H_out * W_out +
                                 c_idx * H_out * W_out +
                                 h_out * W_out + w_out;
                output[output_idx] = sum / count;
            }
        }
    }
}

torch::Tensor conv_subtract_tanh_subtract_hip(
    torch::Tensor input, torch::Tensor filter,
    float subtract1_value, float subtract2_value,
    int K, int S, int P) {

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    auto C_out = filter.size(0);

    int H_out = (H_in + 2 * P - K) / S + 1;
    int W_out = (W_in + 2 * P - K) / S + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const dim3 blocks(N, C_out);
    const dim3 threads(block_size_x, block_size_y);

    conv_subtract_tanh_subtract_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), filter.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, K, S, P, subtract1_value, subtract2_value);

    // Apply tanh activation element-wise
    hipLaunchKernelGGL(tanhf_kernel, blocks, threads, 0, 0),
                       output.data_ptr<float>(), output.data_ptr<float>(), output.numel());

    // Apply second subtraction element-wise
    hipLaunchKernelGGL(subtract_scalar_kernel, blocks, threads, 0, 0),
                       output.data_ptr<float>(), subtract2_value, output.data_ptr<float>(), output.numel());

    return output;
}

torch::Tensor avgpool_hip(
    torch::Tensor input, int K, int S, int P) {

    auto N = input.size(0);
    auto C = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    int H_out = (H_in + 2 * P - K) / S + 1;
    int W_out = (W_in + 2 * P - K) / S + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const dim3 blocks(N, C);
    const dim3 threads(block_size_x, block_size_y);

    avgpool_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, H_in, W_in, K, S, P);

    return output;
}
"""

conv_subtract_tanh_subtract_avgpool = load_inline(
    name="conv_subtract_tanh_subtract_avgpool",
    cpp_sources=conv_subtract_tanh_subtract_avgpool_cpp_source,
    functions=["conv_subtract_tanh_subtract_hip", "avgpool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract1_value, subtract2_value, kernel_size_pool):
        super(ModelNew, self).__init__()
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.subtract1_value = subtract1_value
        self.subtract2_value = subtract2_value
        self.kernel_size_pool = kernel_size_pool
        self.stride_pool = kernel_size_pool # Assuming stride equals kernel size for AvgPool2d by default
        self.padding_pool = 0 # Assuming no padding for AvgPool2d by default

        # Store the loaded HIP functions
        self.conv_subtract_tanh_subtract_op = conv_subtract_tanh_subtract_avgpool.conv_subtract_tanh_subtract_hip
        self.avgpool_op = conv_subtract_tanh_subtract_avgpool.avgpool_hip

    def forward(self, x):
        # Perform the fused convolution, first subtraction, tanh, and second subtraction
        # using the custom HIP kernel.
        x = self.conv_subtract_tanh_subtract_op(
            x, self.conv_weight,
            self.subtract1_value, self.subtract2_value,
            self.conv_weight.size(2), 1, 0 # Convolution stride and padding are fixed at 1 and 0 respectively
        )

        # Perform average pooling using the custom HIP kernel.
        x = self.avgpool_op(
            x,
            self.kernel_size_pool, self.stride_pool, self.padding_pool
        )
        
        return x