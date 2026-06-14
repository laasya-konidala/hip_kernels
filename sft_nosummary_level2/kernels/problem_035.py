import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_subtract_hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

__global__ void conv_subtract_hardswish_kernel(const float* input, float* output, int N, int C, int H_in, int W_in, int H_out, int W_out,
                                             const float* weight, int K, float subtract_value) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int base_output_idx = n_idx * C * H_out * W_out + c_idx * H_out * W_out;

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                int h_start = h_out * 2;
                int w_start = w_out * 2;

                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int current_h_in = h_start + k_h;
                        int current_w_in = w_start + k_w;

                        if (current_h_in >= 0 && current_h_in < H_in && current_w_in >= 0 && current_w_in < W_in) {
                            int input_idx = n_idx * C * H_in * W_in + c_idx * H_in * W_in + current_h_in * W_in + current_w_in;
                            int weight_idx = c_idx * K * K + k_h * K + k_w;
                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }

                sum -= subtract_value;
                // HardSwish: x * torch.clamp(x + 3, 0, 6) / 6
                float y = sum;
                float relu6_val = fmaxf(0.0f, fminf(6.0f, y + 3.0f));
                output[base_output_idx + h_out * W_out + w_out] = y * relu6_val / 6.0f;
            }
        }
    }
}

torch::Tensor conv_subtract_hardswish_hip(torch::Tensor input, torch::Tensor weight, float subtract_value) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    auto C_out = weight.size(0);
    auto K = weight.size(2); // Assuming square kernel

    // Output spatial dimensions for MaxPool2d with kernel_size=2, stride=2 (default)
    auto H_out = (H_in + 1) / 2;
    auto W_out = (W_in + 1) / 2;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const dim3 blocks(H_out, W_out);
    const dim3 threads(block_size_x, block_size_y);

    conv_subtract_hardswish_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C_out, H_in, W_in, H_out, W_out,
        weight.data_ptr<float>(), K, subtract_value
    );

    return output;
}
"""

conv_subtract_hardswish = load_inline(
    name="conv_subtract_hardswish",
    cpp_sources=conv_subtract_hardswish_cpp_source,
    functions=["conv_subtract_hardswish_hip"],
    verbose=True,
)

mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf

__global__ void mish_kernel(const float* input, float* output, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float x = input[idx];
        // Mish: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x))
        float softplus_val = logf(1.0f + expf(x));
        output[idx] = x * tanhf(softplus_val);
    }
}

torch::Tensor mish_hip(torch::Tensor input) {
    auto total_elements = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    mish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), total_elements);

    return output;
}
"""

mish = load_inline(
    name="mish",
    cpp_sources=mish_cpp_source,
    functions=["mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv_weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.subtract_value = subtract_value
        self.pool = nn.MaxPool2d(pool_kernel_size)
        
        self.conv_subtract_hardswish = conv_subtract_hardswish
        self.mish = mish

    def forward(self, x):
        # Perform the fused convolution, subtraction, and HardSwish
        x = self.conv_subtract_hardswish.conv_subtract_hardswish_hip(x, self.conv_weight, self.subtract_value)
        
        # Perform MaxPool2d
        x = self.pool(x)
        
        # Perform Mish activation
        x = self.mish.mish_hip(x)
        
        return x