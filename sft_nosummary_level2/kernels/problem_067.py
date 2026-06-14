import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_gelu_globalavgpool_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff

// GELU approximation using erf
__device__ float gelu_approx(float x) {
    return 0.5f * x * (1.0f + erff(x / sqrtf(2.0f)));
}

__global__ void conv_gelu_globalavgpool_kernel(
    const float* input, const float* weight, float* output,
    int N, int C_in, int H_in, int W_in, int C_out, int K_H, int K_W) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        float sum = 0.0f;
        int total_elements = H_in * W_in;

        for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
            for (int h_out_idx = 0; h_out_idx < 1; ++h_out_idx) { // H_out is always 1 for global avg pool
                for (int w_out_idx = 0; w_out_idx < 1; ++w_out_idx) { // W_out is always 1 for global avg pool
                    for (int k_h_idx = 0; k_h_idx < K_H; ++k_h_idx) {
                        for (int k_w_idx = 0; k_w_idx < K_W; ++k_w_idx) {
                            int h_in_idx = h_out_idx * 1 + k_h_idx; // Stride is 1, so h_out_idx * stride + k_h_idx
                            int w_in_idx = w_out_idx * 1 + k_w_idx; // Stride is 1, so w_out_idx * stride + k_w_idx

                            if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                                float val = input[n_idx * C_in * H_in * W_in +
                                                 c_in_idx * H_in * W_in +
                                                 h_in_idx * W_in +
                                                 w_in_idx];

                                float weight_val = weight[c_out_idx * C_in * K_H * K_W +
                                                        c_in_idx * K_H * K_W +
                                                        k_h_idx * K_W +
                                                        k_w_idx];

                                sum += val * weight_val;
                            }
                        }
                    }
                }
            }
        }

        sum = gelu_approx(sum);
        output[n_idx * C_out + c_out_idx] = sum / total_elements;
    }
}

torch::Tensor conv_gelu_globalavgpool_hip(torch::Tensor input, torch::Tensor weight) {
    // Ensure inputs are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int C_out = weight.size(0);
    int K_H = weight.size(2);
    int K_W = weight.size(3);

    // Create output tensor with shape (N, C_out)
    auto output = torch::empty({N, C_out}, input.options());

    // Define grid and block dimensions for kernel launch
    const int block_size = 256;
    dim3 grid_dim(N, C_out); // Each thread block handles one (N, C_out) pair

    // Launch the HIP kernel
    conv_gelu_globalavgpool_kernel<<<grid_dim, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, K_H, K_W);

    return output;
}
"""

conv_gelu_globalavgpool = load_inline(
    name="conv_gelu_globalavgpool",
    cpp_sources=conv_gelu_globalavgpool_cpp_source,
    functions=["conv_gelu_globalavgpool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.conv_gelu_globalavgpool = conv_gelu_globalavgpool

    def forward(self, x):
        x = self.conv_gelu_globalavgpool.conv_gelu_globalavgpool_hip(x, self.conv_weight)
        return x