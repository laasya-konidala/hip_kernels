import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_softmax_biasadd_scaling_sigmoid_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf
#include <cfloat> // For FLT_MAX

// Softmax kernel
__global__ void softmax_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        int n_idx = idx / (C * H * W);
        int c_idx = (idx / (H * W)) % C;
        int h_idx = (idx / W) % H;
        int w_idx = idx % W;

        // Calculate max_val for numerical stability
        float max_val = -FLT_MAX;
        for (int c = 0; c < C; ++c) {
            int current_idx = n_idx * C * H * W + c * H * W + h_idx * W + w_idx;
            max_val = fmaxf(max_val, input[current_idx]);
        }

        // Sum of exponentials
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            int current_idx = n_idx * C * H * W + c * H * W + h_idx * W + w_idx;
            sum_exp += expf(input[current_idx] - max_val);
        }

        // Final softmax calculation
        int output_idx = n_idx * C * H * W + c_idx * H * W + h_idx * W + w_idx;
        output[output_idx] = expf(input[output_idx] - max_val) / sum_exp;
    }
}

// Bias add kernel
__global__ void bias_add_kernel(const float* input, const float* bias, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        int c_idx = (idx / (H * W)) % C;
        output[idx] = input[idx] + bias[c_idx];
    }
}

// Scaling kernel
__global__ void scaling_kernel(const float* input, float* output, int total_elements, float scaling_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        output[idx] = input[idx] * scaling_factor;
    }
}

// Sigmoid kernel
__global__ void sigmoid_kernel(const float* input, float* output, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        output[idx] = 1.0f / (1.0f + expf(-input[idx]));
    }
}

// Fused kernel for Softmax, BiasAdd, Scaling, and Sigmoid
__global__ void fused_softmax_biasadd_scaling_sigmoid_kernel(
    const float* conv_out, const float* bias, float* final_output,
    int N, int C, int H, int W, float scaling_factor) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        int n_idx = idx / (C * H * W);
        int c_idx = (idx / (H * W)) % C;
        int h_idx = (idx / W) % H;
        int w_idx = idx % W;

        // Calculate max_val for numerical stability
        float max_val = -FLT_MAX;
        for (int c = 0; c < C; ++c) {
            int current_idx = n_idx * C * H * W + c * H * W + h_idx * W + w_idx;
            max_val = fmaxf(max_val, conv_out[current_idx]);
        }

        // Sum of exponentials
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            int current_idx = n_idx * C * H * W + c * H * W + h_idx * W + w_idx;
            sum_exp += expf(conv_out[current_idx] - max_val);
        }

        // Final softmax calculation
        int current_idx = n_idx * C * H * W + c_idx * H * W + h_idx * W + w_idx;
        float softmax_val = expf(conv_out[current_idx] - max_val) / sum_exp;

        // BiasAdd
        float biased_val = softmax_val + bias[c_idx];

        // Scaling
        float scaled_val = biased_val * scaling_factor;

        // Sigmoid
        final_output[idx] = 1.0f / (1.0f + expf(-scaled_val));
    }
}

torch::Tensor fused_conv_transpose_softmax_biasadd_scaling_sigmoid_hip(
    torch::Tensor conv_out, torch::Tensor bias, float scaling_factor) {

    auto N = conv_out.size(0);
    auto C = conv_out.size(1);
    auto H = conv_out.size(2);
    auto W = conv_out.size(3);
    auto total_elements = N * C * H * W;

    auto final_output = torch::empty_like(conv_out);

    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_softmax_biasadd_scaling_sigmoid_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(), bias.data_ptr<float>(), final_output.data_ptr<float>(),
        N, C, H, W, scaling_factor);

    return final_output;
}
"""

fused_ops = load_inline(
    name="fused_conv_transpose_softmax_biasadd_scaling_sigmoid",
    cpp_sources=conv_transpose_softmax_biasadd_scaling_sigmoid_cpp_source,
    functions=["fused_conv_transpose_softmax_biasadd_scaling_sigmoid_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scaling_factor = scaling_factor
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv_transpose(x)
        return self.fused_ops.fused_conv_transpose_softmax_biasadd_scaling_sigmoid_hip(x, self.bias, self.scaling_factor)