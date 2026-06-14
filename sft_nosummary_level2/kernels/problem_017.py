import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_instance_norm_divide_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void conv_instance_norm_divide_kernel(
    const float* conv_out_ptr, float* out_ptr,
    int N, int C, int H, int W, float divide_by) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        float sum = 0.0f;
        float sum_sq = 0.0f;
        int total_elements = H * W;

        // Calculate mean and variance for the current (N, C) slice
        for (int hw_idx = 0; hw_idx < total_elements; ++hw_idx) {
            float val = conv_out_ptr[n_idx * C * H * W + c_idx * H * W + hw_idx];
            sum += val;
            sum_sq += val * val;
        }

        float mean = sum / total_elements;
        float variance = sum_sq / total_elements - mean * mean;
        float std_dev = sqrtf(fmaxf(variance, 0.0f)); // fmaxf to prevent negative variance due to FP errors

        // Apply instance normalization and division
        for (int hw_idx = 0; hw_idx < total_elements; ++hw_idx) {
            float val = conv_out_ptr[n_idx * C * H * W + c_idx * H * W + hw_idx];
            out_ptr[n_idx * C * H * W + c_idx * H * W + hw_idx] = ((val - mean) / std_dev) / divide_by;
        }
    }
}

torch::Tensor conv_instance_norm_divide_hip(torch::Tensor conv_out, float divide_by) {
    auto N = conv_out.size(0);
    auto C = conv_out.size(1);
    auto H = conv_out.size(2);
    auto W = conv_out.size(3);
    auto out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int num_blocks_x = N;
    const int num_blocks_y = C;

    dim3 grid_dim(num_blocks_x, num_blocks_y);
    dim3 block_dim(block_size);

    conv_instance_norm_divide_kernel<<<grid_dim, block_dim>>>(
        conv_out.data_ptr<float>(), out.data_ptr<float>(),
        N, C, H, W, divide_by);

    return out;
}
"""

conv_instance_norm_divide = load_inline(
    name="conv_instance_norm_divide",
    cpp_sources=conv_instance_norm_divide_cpp_source,
    functions=["conv_instance_norm_divide_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divide_by) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.divide_by = divide_by
        self.conv_instance_norm_divide = conv_instance_norm_divide

    def forward(self, x):
        x = self.conv(x)
        return self.conv_instance_norm_divide.conv_instance_norm_divide_hip(x, self.divide_by)