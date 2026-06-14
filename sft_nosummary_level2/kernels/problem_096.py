import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_multiply_max_global_avgpool_clamp_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void conv_transpose_multiply_max_global_avgpool_clamp_kernel(
    const float* conv_out_ptr, float scale, int C, int D, int H, int W,
    const float* maxpool_in_ptr, int D_out, int H_out, int W_out,
    float clamp_min, float clamp_max, float* out_ptr) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        // Global reduction for maxpool output
        float max_val = -FLT_MAX;
        for (int c = 0; c < C; ++c) {
            for (int d = 0; d < D_out; ++d) {
                for (int h = 0; h < H_out; ++h) {
                    for (int w = 0; w < W_out; ++w) {
                        int linear_idx = c * D_out * H_out * W_out + d * H_out * W_out + h * W_out + w;
                        max_val = fmaxf(max_val, maxpool_in_ptr[linear_idx]);
                    }
                }
            }
        }

        // Global reduction for global avgpool output
        float sum_val = 0.0f;
        int total_elements = C * D * H * W;
        for (int i = 0; i < total_elements; ++i) {
            sum_val += conv_out_ptr[i] * scale;
        }
        float avg_val = sum_val / total_elements;

        // Clamp operation
        avg_val = fmaxf(avg_val, clamp_min);
        avg_val = fminf(avg_val, clamp_max);

        out_ptr[0] = avg_val;
    }
}

torch::Tensor conv_transpose_multiply_max_global_avgpool_clamp_hip(
    torch::Tensor conv_out, float scale,
    torch::Tensor maxpool_in, int D_out, int H_out, int W_out,
    float clamp_min, float clamp_max) {

    auto C = conv_out.size(1);
    auto D = conv_out.size(2);
    auto H = conv_out.size(3);
    auto W = conv_out.size(4);

    auto out = torch::empty({1, 1, 1}, conv_out.options());

    const int block_size = 256;
    const int num_blocks = 1; // Only one block needed for global reduction

    conv_transpose_multiply_max_global_avgpool_clamp_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(), scale, C, D, H, W,
        maxpool_in.data_ptr<float>(), D_out, H_out, W_out,
        clamp_min, clamp_max, out.data_ptr<float>());

    return out;
}
"""

conv_transpose_multiply_max_global_avgpool_clamp = load_inline(
    name="conv_transpose_multiply_max_global_avgpool_clamp",
    cpp_sources=conv_transpose_multiply_max_global_avgpool_clamp_cpp_source,
    functions=["conv_transpose_multiply_max_global_avgpool_clamp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale, maxpool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale = scale
        self.maxpool = nn.MaxPool3d(kernel_size=maxpool_kernel_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.clamp_min = 0
        self.clamp_max = 1
        self.fused_op = conv_transpose_multiply_max_global_avgpool_clamp

    def forward(self, x):
        # Perform ConvTranspose3d
        conv_out = self.conv_transpose(x)

        # Perform MaxPool3d
        maxpool_out = self.maxpool(conv_out)

        # Get the output shape of MaxPool3d
        D_out = maxpool_out.size(2)
        H_out = maxpool_out.size(3)
        W_out = maxpool_out.size(4)

        # Call the fused HIP kernel for multiplication, global avgpool, and clamp
        return self.fused_op.conv_transpose_multiply_max_global_avgpool_clamp_hip(
            conv_out, self.scale, maxpool_out, D_out, H_out, W_out, self.clamp_min, self.clamp_max)