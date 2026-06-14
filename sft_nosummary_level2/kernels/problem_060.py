import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_swish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void conv_transpose_swish_kernel(const float* input, float* output, int N, int C, int D, int H, int W,
                                            int K, int S, int P, int G) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        int w = idx % W;
        int h = (idx / W) % H;
        int d = (idx / (W * H)) % D;
        int c = (idx / (W * H * D)) % C;
        int n = idx / (W * H * D * C);

        float val = 0.0f;
        int kernel_volume = K * K * K;
        int input_slice_size = D * H * W;

        // Calculate output spatial coordinates
        int od = d * S - P;
        int oh = h * S - P;
        int ow = w * S - P;

        // Group index
        int group_idx = c / (C / G);

        // Iterate over input channels in the current group
        for (int gc = 0; gc < C / G; ++gc) {
            int input_c = group_idx * (C / G) + gc;
            int output_c = group_idx * (C / G) + gc;

            // Iterate over kernel elements
            for (int kd = 0; kd < K; ++kd) {
                for (int kh = 0; kh < K; ++kh) {
                    for (int kw = 0; kw < K; ++kw) {
                        int id = od - kd;
                        int ih = oh - kh;
                        int iw = ow - kw;

                        // Check bounds for input
                        if (id >= 0 && id < D && ih >= 0 && ih < H && iw >= 0 && iw < W) {
                            int input_idx = n * input_slice_size * C + input_c * input_slice_size + id * H * W + ih * W + iw;
                            int kernel_idx = output_c * kernel_volume + kd * K * K + kh * K + kw;
                            val += input[input_idx] * kernel[kernel_idx];
                        }
                    }
                }
            }
        }

        // Apply Swish activation: x * sigmoid(x)
        val = val * (1.0f / (1.0f + expf(-val)));
        output[idx] = val;
    }
}

torch::Tensor conv_transpose_swish_hip(torch::Tensor input, torch::Tensor weight, int N, int C, int D, int H, int W,
                                       int K, int S, int P, int G) {
    auto output = torch::zeros({N, C, D, H, W}, input.options());

    const int block_size = 256;
    const int num_blocks = (N * C * D * H * W + block_size - 1) / block_size;

    conv_transpose_swish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W, K, S, P, G);

    return output;
}
"""

conv_transpose_swish = load_inline(
    name="conv_transpose_swish",
    cpp_sources=conv_transpose_swish_cpp_source,
    functions=["conv_transpose_swish_hip"],
    verbose=True,
)

group_norm_hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void group_norm_hardswish_kernel(const float* input, float* output, int N, int C, int D, int H, int W,
                                            int G, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        int w = idx % W;
        int h = (idx / W) % H;
        int d = (idx / (W * H)) % D;
        int c = (idx / (W * H * D)) % C;
        int n = idx / (W * H * D * C);

        // Group index
        int group_idx = c / (C / G);

        // Calculate mean and variance for the current group
        float sum = 0.0f;
        float sum_sq = 0.0f;
        int group_size = D * H * W;

        for (int gc = 0; gc < C / G; ++gc) {
            int current_c = group_idx * (C / G) + gc;
            int base_idx = n * C * D * H * W + current_c * group_size + d * H * W + h * W + w;
            sum += input[base_idx];
            sum_sq += input[base_idx] * input[base_idx];
        }

        float mean = sum / (C / G);
        float var = sum_sq / (C / G) - mean * mean;
        float std_dev = sqrtf(var + eps);

        // Normalize and apply HardSwish activation: x * min(max(x + 3, 0), 6) / 6
        float val = (input[idx] - mean) / std_dev;
        val = val * fminf(fmaxf(val + 3.0f, 0.0f), 6.0f) / 6.0f;
        output[idx] = val;
    }
}

torch::Tensor group_norm_hardswish_hip(torch::Tensor input, int N, int C, int D, int H, int W, int G, float eps) {
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (N * C * D * H * W + block_size - 1) / block_size;

    group_norm_hardswish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C, D, H, W, G, eps);

    return output;
}
"""

group_norm_hardswish = load_inline(
    name="group_norm_hardswish",
    cpp_sources=group_norm_hardswish_cpp_source,
    functions=["group_norm_hardswish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, groups, eps, bias=True) -> None:
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias)
        self.groups = groups
        self.eps = eps
        self.conv_transpose_swish = conv_transpose_swish
        self.group_norm_hardswish = group_norm_hardswish

    def forward(self, x):
        # Extract parameters for the custom kernels
        N, C_in, D, H, W = x.shape
        _, C_out, D_out, H_out, W_out = self.conv_transpose(x).shape
        K = self.conv_transpose.kernel_size[0]
        S = self.conv_transpose.stride[0]
        P = self.conv_transpose.padding[0]

        # Call the fused ConvTranspose3d + Swish kernel
        x = self.conv_transpose_swish.conv_transpose_swish_hip(x, self.conv_transpose.weight, N, C_in, D, H, W, K, S, P, self.groups)
        
        # Call the fused GroupNorm + HardSwish kernel
        x = self.group_norm_hardswish.group_norm_hardswish_hip(x, N, C_out, D_out, H_out, W_out, self.groups, self.eps)
        
        return x