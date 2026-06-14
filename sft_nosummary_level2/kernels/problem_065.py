import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_avgpool_sigmoid_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void conv_avgpool_sigmoid_sum_kernel(
    const float* input, const float* weight, float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int P_K,
    int H_out, int W_out) {

    int n_idx = blockIdx.x;

    if (n_idx < N) {
        float sum_val = 0.0f;
        for (int c_out = 0; c_out < C_out; ++c_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float avg_pool_val = 0.0f;
                    int avg_pool_count = 0;

                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in = h_out * P_K + k_h;
                            int w_in = w_out * P_K + k_w;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                float conv_val = 0.0f;
                                for (int c_in = 0; c_in < C_in; ++c_in) {
                                    int input_idx = n_idx * C_in * H_in * W_in +
                                                     c_in * H_in * W_in +
                                                     h_in * W_in + w_in;
                                    int weight_idx = c_out * C_in * K * K +
                                                      c_in * K * K +
                                                      k_h * K + k_w;
                                    conv_val += input[input_idx] * weight[weight_idx];
                                }
                                avg_pool_val += 1.0f / (1.0f + expf(-conv_val)); // Sigmoid
                                avg_pool_count++;
                            }
                        }
                    }
                    if (avg_pool_count > 0) {
                        avg_pool_val /= avg_pool_count;
                        sum_val += avg_pool_val;
                    }
                }
            }
        }
        output[n_idx] = sum_val;
    }
}

torch::Tensor conv_avgpool_sigmoid_sum_hip(
    torch::Tensor input, torch::Tensor weight) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size for conv
    int P_K = weight.size(2); // Kernel size for avg pool (assuming square kernel)

    int H_out = (H_in - K) + 1;
    int W_out = (W_in - K) + 1;

    auto output = torch::empty({N}, input.options());

    const int block_size = 256;
    const int num_blocks = N;

    conv_avgpool_sigmoid_sum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, K, P_K, H_out, W_out);

    return output;
}
"""

conv_avgpool_sigmoid_sum = load_inline(
    name="conv_avgpool_sigmoid_sum",
    cpp_sources=conv_avgpool_sigmoid_sum_cpp_source,
    functions=["conv_avgpool_sigmoid_sum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.pool_kernel_size = pool_kernel_size
        self.conv_avgpool_sigmoid_sum = conv_avgpool_sigmoid_sum

    def forward(self, x):
        return self.conv_avgpool_sigmoid_sum.conv_avgpool_sigmoid_sum_hip(x, self.conv_weight)