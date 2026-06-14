import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_scale_min_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void conv_scale_min_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int h_out = H_in;
        int w_out = W_in;

        for (int h = 0; h < h_out; ++h) {
            for (int w = 0; w < w_out; ++w) {
                float sum = 0.0f;
                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in = h * S + k_h - P;
                            int w_in = w * S + k_w - P;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                sum += input[n_idx * C_in * H_in * W_in +
                                            c_in_idx * H_in * W_in +
                                            h_in * W_in + w_in] *
                                       weight[c_out_idx * C_in * K * K +
                                              c_in_idx * K * K +
                                              k_h * K + k_w];
                            }
                        }
                    }
                }
                output[n_idx * C_out * H_out * W_out +
                       c_out_idx * H_out * W_out +
                       h * W_out + w] = sum;
            }
        }
    }
}

__global__ void scale_min_kernel(
    const float* input,
    float* output,
    float scale_factor,
    int N, int C_out, int H_out, int W_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C_out * H_out * W_out;

    if (idx < total_elements) {
        float val = input[idx] * scale_factor;
        int c_idx = (idx / (H_out * W_out)) % C_out;

        // Find the minimum value along the channel dimension for the current (N, H, W) slice
        float min_val = FLT_MAX;
        for (int c = 0; c < C_out; ++c) {
            int current_idx = idx - c_idx * H_out * W_out + c * H_out * W_out;
            if (input[current_idx] * scale_factor < min_val) {
                min_val = input[current_idx] * scale_factor;
            }
        }
        output[idx] = min_val;
    }
}

torch::Tensor conv_scale_min_hip(torch::Tensor input, torch::Tensor weight, float scale_factor) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    auto C_out = weight.size(0);
    auto K = weight.size(2); // Assuming square kernel
    auto S = 1; // Stride
    auto P = 0; // Padding

    auto H_out = H_in; // No padding, stride 1
    auto W_out = W_in; // No padding, stride 1

    auto output_conv = torch::empty({N, C_out, H_out, W_out}, input.options());
    auto output_final = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_conv = 256;
    const int num_blocks_x_conv = N;
    const int num_blocks_y_conv = C_out;

    hipLaunchKernelGGL(conv_scale_min_kernel,
                       dim3(num_blocks_x_conv, num_blocks_y_conv),
                       dim3(block_size_conv),
                       0,
                       0,
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output_conv.data_ptr<float>(),
                       N, C_in, H_in, W_in,
                       C_out, K, S, P);

    const int block_size_scale_min = 256;
    const int num_blocks_scale_min = (N * C_out * H_out * W_out + block_size_scale_min - 1) / block_size_scale_min;

    hipLaunchKernelGGL(scale_min_kernel,
                       dim3(num_blocks_scale_min),
                       dim3(block_size_scale_min),
                       0,
                       0,
                       output_conv.data_ptr<float>(),
                       output_final.data_ptr<float>(),
                       scale_factor,
                       N, C_out, H_out, W_out);

    return output_final;
}
"""

conv_scale_min = load_inline(
    name="conv_scale_min",
    cpp_sources=conv_scale_min_cpp_source,
    functions=["conv_scale_min_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.scale_factor = scale_factor
        self.conv_scale_min = conv_scale_min

    def forward(self, x):
        return self.conv_scale_min.conv_scale_min_hip(x, self.conv_weight, self.scale_factor)