import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_maxpool_mean_tanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void fused_conv_transpose_maxpool_mean_tanh_kernel(
    const float* conv_weight, const float* conv_bias, const float* input,
    float* temp_output, float* final_output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P,
    int MP_K, int MP_S,
    float hardtanh_min, float hardtanh_max) {

    // ConvTranspose2d parameters
    int H_out = (H_in - 1) * S - 2 * P + K;
    int W_out = (W_in - 1) * S - 2 * P + K;

    // MaxPool2d parameters
    int H_mp_out = (H_out + MP_S - 1) / MP_S;
    int W_mp_out = (W_out + MP_S - 1) / MP_S;

    // Each thread processes one output channel for one batch item
    int total_output_elements = N * C_out;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_output_elements) {
        int n = idx / C_out;
        int c_out = idx % C_out;

        // Temporary storage for MaxPool2d output (before mean)
        float temp[H_mp_out][W_mp_out];
        #pragma unroll
        for (int h_mp = 0; h_mp < H_mp_out; ++h_mp) {
            #pragma unroll
            for (int w_mp = 0; w_mp < W_mp_out; ++w_mp) {
                temp[h_mp][w_mp] = -INFINITY; // Initialize with negative infinity for max pooling
            }
        }

        // Perform ConvTranspose2d and then MaxPool2d
        for (int h_in = 0; h_in < H_in; ++h_in) {
            for (int w_in = 0; w_in < W_in; ++w_in) {
                float val = conv_bias[c_out];
                for (int c_in = 0; c_in < C_in; ++c_in) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int i = h_in * S - P + k_h;
                            int j = w_in * S - P + k_w;
                            if (i >= 0 && i < H_out && j >= 0 && j < W_out) {
                                int input_idx = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
                                int weight_idx = c_out * C_in * K * K + c_in * K * K + k_h * K + k_w;
                                val += conv_weight[weight_idx] * input[input_idx];
                            }
                        }
                    }
                }

                // Hardtanh activation
                val = (val > hardtanh_max) ? hardtanh_max : ((val < hardtanh_min) ? hardtanh_min : val);

                // MaxPool2d (using max reduction)
                for (int h_mp = 0; h_mp < H_mp_out; ++h_mp) {
                    for (int w_mp = 0; w_mp < W_mp_out; ++w_mp) {
                        int h_start = h_mp * MP_S;
                        int w_start = w_mp * MP_S;
                        if (h_in >= h_start && h_in < h_start + MP_K && w_in >= w_start && w_in < w_start + MP_K) {
                            temp[h_mp][w_mp] = fmaxf(temp[h_mp][w_mp], val);
                        }
                    }
                }
            }
        }

        // Store temporary MaxPool2d output
        for (int h_mp = 0; h_mp < H_mp_out; ++h_mp) {
            for (int w_mp = 0; w_mp < W_mp_out; ++w_mp) {
                int temp_idx = n * C_out * H_mp_out * W_mp_out + c_out * H_mp_out * W_mp_out + h_mp * W_mp_out + w_mp;
                temp_output[temp_idx] = temp[h_mp][w_mp];
            }
        }

        // Calculate mean of MaxPool2d output (over spatial dimensions)
        float sum = 0.0f;
        for (int h_mp = 0; h_mp < H_mp_out; ++h_mp) {
            for (int w_mp = 0; w_mp < W_mp_out; ++w_mp) {
                int temp_idx = n * C_out * H_mp_out * W_mp_out + c_out * H_mp_out * W_mp_out + h_mp * W_mp_out + w_mp;
                sum += temp_output[temp_idx];
            }
        }
        float mean_val = sum / (H_mp_out * W_mp_out);

        // Tanh activation
        float final_val = tanhf(mean_val);

        // Store final output
        int final_idx = n * C_out + c_out;
        final_output[final_idx] = final_val;
    }
}

torch::Tensor fused_conv_transpose_maxpool_mean_tanh_hip(
    torch::Tensor conv_weight, torch::Tensor conv_bias, torch::Tensor input,
    int C_out, int K, int S, int P,
    int MP_K, int MP_S,
    float hardtanh_min, float hardtanh_max) {

    // Input tensor dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Create temporary tensor for MaxPool2d output
    int H_out = (H_in - 1) * S - 2 * P + K;
    int W_out = (W_in - 1) * S - 2 * P + K;
    int H_mp_out = (H_out + MP_S - 1) / MP_S;
    int W_mp_out = (W_out + MP_S - 1) / MP_S;
    auto temp_output = torch::empty({N, C_out, H_mp_out, W_mp_out}, input.options());

    // Create final output tensor for mean and tanh
    auto final_output = torch::empty({N, C_out}, input.options());

    const int total_output_elements = N * C_out;
    const int block_size = 256;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    fused_conv_transpose_maxpool_mean_tanh_kernel<<<num_blocks, block_size>>>(
        conv_weight.data_ptr<float>(), conv_bias.data_ptr<float>(), input.data_ptr<float>(),
        temp_output.data_ptr<float>(), final_output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, S, P,
        MP_K, MP_S,
        hardtanh_min, hardtanh_max);

    return final_output;
}
"""

fused_ops = load_inline(
    name="fused_conv_transpose_maxpool_mean_tanh",
    cpp_sources=conv_transpose_maxpose_mean_tanh_cpp_source,
    functions=["fused_conv_transpose_maxpool_mean_tanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, maxpool_kernel_size, maxpool_stride, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size, stride=maxpool_stride)
        self.hardtanh = nn.Hardtanh(min_val=hardtanh_min, max_val=hardtanh_max)
        
        # Store weights and biases for the custom kernel
        self.conv_weight = self.conv_transpose.weight
        self.conv_bias = self.conv_transpose.bias
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.maxpool_kernel_size = maxpool_kernel_size
        self.maxpool_stride = maxpool_stride
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max
        
        self.fused_op = fused_ops

    def forward(self, x):
        # Call the fused HIP kernel for ConvTranspose2d, MaxPool2d, Hardtanh, Mean, and Tanh
        return self.fused_op.fused_conv_transpose_maxpool_mean_tanh_hip(
            self.conv_weight, self.conv_bias, x,
            self.conv_transpose.out_channels, self.kernel_size, self.stride, self.padding,
            self.maxpool_kernel_size, self.maxpool_stride,
            self.hardtanh_min, self.hardtanh_max)