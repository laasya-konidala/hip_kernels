import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_min_tanh_tanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void conv_min_tanh_tanh_kernel(
    const float* conv_out_ptr, float* final_out_ptr,
    int N, int C_in, int H_out, int W_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H_out * W_out;

    if (idx < total_elements) {
        int n_idx = idx / (H_out * W_out);
        int hw_idx = idx % (H_out * W_out);
        int h_idx = hw_idx / W_out;
        int w_idx = hw_idx % W_out;

        float min_val = INFINITY;
        for (int c_idx = 0; c_idx < C_in; ++c_idx) {
            int current_idx = n_idx * C_in * H_out * W_out +
                              c_idx * H_out * W_out +
                              h_idx * W_out + w_idx;
            min_val = fminf(min_val, conv_out_ptr[current_idx]);
        }

        // Apply double Tanh activation
        float tanh_val = tanhf(min_val);
        final_out_ptr[idx] = tanhf(tanh_val);
    }
}

torch::Tensor conv_min_tanh_tanh_hip(torch::Tensor conv_out) {
    auto N = conv_out.size(0);
    auto C_in = conv_out.size(1);
    auto H_out = conv_out.size(2);
    auto W_out = conv_out.size(3);

    auto final_out = torch::empty({N, 1, H_out, W_out}, conv_out.options());

    const int block_size = 256;
    const int total_elements = N * H_out * W_out;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_min_tanh_tanh_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(), final_out.data_ptr<float>(),
        N, C_in, H_out, W_out);

    return final_out;
}
"""

conv_min_tanh_tanh = load_inline(
    name="conv_min_tanh_tanh",
    cpp_sources=conv_min_tanh_tanh_cpp_source,
    functions=["conv_min_tanh_tanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.conv_min_tanh_tanh = conv_min_tanh_tanh

    def forward(self, x):
        x = self.conv(x)
        return self.conv_min_tanh_tanh.conv_min_tanh_tanh_hip(x)