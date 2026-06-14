import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_softmax_sigmoid_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf

__global__ void fused_conv_transpose_softmax_sigmoid_kernel(
    const float* conv_out_ptr, float* final_out_ptr,
    int N, int C, int D, int H, int W) {

    int total_elements = N * C * D * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For a tensor (N, C, D, H, W), the channel index 'c' for element 'idx' is:
        // idx = n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c = (idx / (D * H * W)) % C;
        int c_idx = (idx / (D * H * W)) % C;

        float val = conv_out_ptr[idx];

        // Softmax calculation: exp(val) / sum(exp(all_vals_in_same_channel))
        // We need to calculate the denominator first (sum of exponentials for the same channel)
        float sum_exp_val_in_channel = 0.0f;
        for (int i = 0; i < total_elements; ++i) {
            if (((i / (D * H * W)) % C) == c_idx) {
                sum_exp_val_in_channel += expf(conv_out_ptr[i]);
            }
        }

        float softmax_val = expf(val) / sum_exp_val_in_channel;

        // Sigmoid calculation: 1 / (1 + exp(-softmax_val))
        float sigmoid_val = 1.0f / (1.0f + expf(-softmax_val));

        final_out_ptr[idx] = sigmoid_val;
    }
}

torch::Tensor fused_conv_transpose_softmax_sigmoid_hip(torch::Tensor conv_out) {
    auto N = conv_out.size(0);
    auto C = conv_out.size(1);
    auto D = conv_out.size(2);
    auto H = conv_out.size(3);
    auto W = conv_out.size(4);

    auto final_out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int num_blocks = (N * C * D * H * W + block_size - 1) / block_size;

    fused_conv_transpose_softmax_sigmoid_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(), final_out.data_ptr<float>(),
        N, C, D, H, W);

    return final_out;
}
"""

fused_conv_transpose_softmax_sigmoid = load_inline(
    name="fused_conv_transpose_softmax_sigmoid",
    cpp_sources=conv_transpose_softmax_sigmoid_cpp_source,
    functions=["fused_conv_transpose_softmax_sigmoid_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias)
        self.fused_op = fused_conv_transpose_softmax_sigmoid

    def forward(self, x):
        x = self.conv_transpose(x)
        return self.fused_op.fused_conv_transpose_softmax_sigmoid_hip(x)