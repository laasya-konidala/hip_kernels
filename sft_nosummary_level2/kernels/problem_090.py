import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_leakyrelu_sum_clamp_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf, erff

// Fused kernel for Conv3d, LeakyReLU, Element-wise Sum, Clamp, and GELU
__global__ void conv3d_leakyrelu_sum_clamp_gelu_kernel(
    const float* input,
    const float* weight,
    const float* sum_tensor,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int K_d, int K_h, int K_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float leaky_relu_slope,
    float clamp_min,
    float clamp_max) {

    int n_idx = blockIdx.x;
    int total_output_elements = N * C_out * D_out * H_out * W_out;

    if (n_idx < total_output_elements) {
        int w_out = n_idx % W_out;
        int h_out = (n_idx / W_out) % H_out;
        int d_out = (n_idx / (W_out * H_out)) % D_out;
        int c_out = (n_idx / (W_out * H_out * D_out)) % C_out;
        int n = n_idx / (W_out * H_out * D_out * C_out);

        float sum_val = 0.0f;
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int k_d = 0; k_d < K_d; ++k_d) {
                for (int k_h = 0; k_h < K_h; ++k_h) {
                    for (int k_w = 0; k_w < K_w; ++k_w) {
                        int d_in = d_out * stride_d - padding_d + k_d;
                        int h_in = h_out * stride_h - padding_h + k_h;
                        int w_in = w_out * stride_w - padding_w + k_w;

                        if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            int input_idx = n * (C_in * D_in * H_in * W_in) +
                                            c_in * (D_in * H_in * W_in) +
                                            d_in * (H_in * W_in) +
                                            h_in * W_in +
                                            w_in;

                            int weight_idx = c_out * (C_in * K_d * K_h * K_w) +
                                             c_in * (K_d * K_h * K_w) +
                                             k_d * (K_h * K_w) +
                                             k_h * K_w +
                                             k_w;

                            sum_val += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
            }
        }

        // Apply LeakyReLU
        sum_val = (sum_val > 0.0f) ? sum_val : sum_val * leaky_relu_slope;

        // Add sum_tensor
        int sum_tensor_idx = c_out;
        sum_val += sum_tensor[sum_tensor_idx];

        // Clamp
        sum_val = fmaxf(clamp_min, fminf(sum_val, clamp_max));

        // GELU (using approximation with erff)
        sum_val = 0.5f * sum_val * (1.0f + erff(sum_val / M_SQRT1_2F));
        
        output[n_idx] = sum_val;
    }
}

torch::Tensor conv3d_leakyrelu_sum_clamp_gelu_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor sum_tensor,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int K_d, int K_h, int K_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    float leaky_relu_slope,
    float clamp_min,
    float clamp_max) {

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const int total_output_elements = N * C_out * D_out * H_out * W_out;
    const int block_size = 256;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    conv3d_leakyrelu_sum_clamp_gelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        sum_tensor.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        K_d, K_h, K_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        leaky_relu_slope,
        clamp_min,
        clamp_max);

    return output;
}
"""

conv3d_leakyrelu_sum_clamp_gelu = load_inline(
    name="conv3d_leakyrelu_sum_clamp_gelu",
    cpp_sources=conv3d_leakyrelu_sum_clamp_gelu_cpp_source,
    functions=["conv3d_leakyrelu_sum_clamp_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape))
        self.kernel_size = kernel_size
        self.stride = self.conv.stride
        self.padding = self.conv.padding
        self.dilation = self.conv.dilation
        self.groups = self.conv.groups
        self.leaky_relu_slope = 0.2
        self.clamp_min = -1.0
        self.clamp_max = 1.0

    def forward(self, x):
        # Get dimensions
        N, C_in, D_in, H_in, W_in = x.shape
        C_out = self.conv.out_channels
        D_out, H_out, W_out = self._get_output_shape(D_in, H_in, W_in)

        # Call fused HIP kernel
        return conv3d_leakyrelu_sum_clamp_gelu.conv3d_leakyrelu_sum_clamp_gelu_hip(
            x,
            self.conv.weight,
            self.sum_tensor,
            N, C_in, D_in, H_in, W_in,
            C_out, D_out, H_out, W_out,
            self.kernel_size, self.kernel_size, self.kernel_size,
            self.stride, self.stride, self.stride,
            self.padding, self.padding, self.padding,
            self.leaky_relu_slope,
            self.clamp_min,
            self.clamp_max
        )

    def _get_output_shape(self, D_in, H_in, W_in):
        D_out = (D_in + 2 * self.padding[0] - self.dilation[0] * (self.kernel_size - 1) - 1) // self.stride[0] + 1
        H_out = (H_in + 2 * self.padding[1] - self.dilation[1] * (self.kernel_size - 1) - 1) // self.stride[1] + 1
        W_out = (W_in + 2 * self.padding[2] - self.dilation[2] * (self.kernel_size - 1) - 1) // self.stride[2] + 1
        return D_out, H_out, W_out