import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_divide_max_globalavgpool_biasadd_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void fused_conv_divide_max_kernel(
    const float* input, const float* weight, float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int K_d, int K_h, int K_w, int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w, float divisor) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        int D_out = (D_in + 2 * P_d - K_d) / S_d + 1;
        int H_out = (H_in + 2 * P_h - K_h) / S_h + 1;
        int W_out = (W_in + 2 * P_w - K_w) / S_w + 1;

        for (int d = 0; d < D_out; ++d) {
            for (int h = 0; h < H_out; ++h) {
                for (int w = 0; w < W_out; ++w) {
                    float max_val = -FLT_MAX;
                    for (int kd = 0; kd < K_d; ++kd) {
                        for (int kh = 0; kh < K_h; ++kh) {
                            for (int kw = 0; kw < K_w; ++kw) {
                                int di = d * S_d - P_d + kd;
                                int hi = h * S_h - P_h + kh;
                                int wi = w * S_w - P_w + kw;

                                if (di >= 0 && di < D_in && hi >= 0 && hi < H_in && wi >= 0 && wi < W_in) {
                                    float val = input[n_idx * C_in * D_in * H_in * W_in +
                                                     c_idx * D_in * H_in * W_in +
                                                     di * H_in * W_in +
                                                     hi * W_in +
                                                     wi] *
                                                weight[c_idx * C_in * K_d * K_h * K_w +
                                                       kd * C_in * K_h * K_w +
                                                       kh * C_in * K_w +
                                                       kw * C_in +
                                                       c_idx];
                                    if (val > max_val) {
                                        max_val = val;
                                    }
                                }
                            }
                        }
                    }
                    output[n_idx * C_out * D_out * H_out * W_out +
                           c_idx * D_out * H_out * W_out +
                           d * H_out * W_out +
                           h * W_out +
                           w] = max_val / divisor;
                }
            }
        }
    }
}

__global__ void fused_globalavgpool_biasadd_sum_kernel(
    const float* input, const float* bias, float* output,
    int N, int C_out, int D_in, int H_in, int W_in, int sum_dim) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        float sum_val = 0.0f;
        for (int d = 0; d < D_in; ++d) {
            for (int h = 0; h < H_in; ++h) {
                for (int w = 0; w < W_in; ++w) {
                    sum_val += input[n_idx * C_out * D_in * H_in * W_in +
                                   c_idx * D_in * H_in * W_in +
                                   d * H_in * W_in +
                                   h * W_in +
                                   w] + bias[c_idx];
                }
            }
        }
        output[n_idx * C_out + c_idx] = sum_val;
    }
}

torch::Tensor fused_conv_divide_max_globalavgpool_biasadd_sum_hip(
    torch::Tensor input, torch::Tensor weight, float divisor, torch::Tensor bias, int sum_dim) {

    // Input validation
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");

    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(weight.is_floating_point(), "Weight tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");

    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C_in, D, H, W)");
    TORCH_CHECK(weight.dim() == 5, "Weight tensor must be 5-dimensional (C_out, C_in, K_d, K_h, K_w)");
    TORCH_CHECK(bias.dim() == 4, "Bias tensor must be 4-dimensional (C_out, 1, 1, 1)");

    // Extract dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    int S_d = 1; // Stride defaults to 1 if not specified
    int S_h = 1;
    int S_w = 1;

    int P_d = 0; // Padding defaults to 0 if not specified
    int P_h = 0;
    int P_w = 0;

    // Calculate output dimensions for conv_divide_max
    int D_out_conv = (D_in + 2 * P_d - K_d) / S_d + 1;
    int H_out_conv = (H_in + 2 * P_h - K_h) / S_h + 1;
    int W_out_conv = (W_in + 2 * P_w - K_w) / S_w + 1;

    // Create intermediate output tensor for conv_divide_max
    auto conv_divide_max_out = torch::empty({N, C_out, D_out_conv, H_out_conv, W_out_conv}, input.options());

    // Launch fused_conv_divide_max_kernel
    const int block_size_3d = 256;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;
    dim3 grid(num_blocks_x, num_blocks_y);
    fused_conv_divide_max_kernel<<<grid, block_size_3d>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), conv_divide_max_out.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, K_d, K_h, K_w, S_d, S_h, S_w,
        P_d, P_h, P_w, divisor
    );

    // MaxPool3d with pool_size=(2,2,2) is equivalent to strided convolution with stride=2
    // So we need to downsample the conv_divide_max_out tensor by a factor of 2 in each dimension
    int D_out_pool = (D_out_conv + 1) / 2;
    int H_out_pool = (H_out_conv + 1) / 2;
    int W_out_pool = (W_out_conv + 1) / 2;

    auto max_pooled_out = torch::empty({N, C_out, D_out_pool, H_out_pool, W_out_pool}, input.options());
    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C_out; ++c) {
            for (int d = 0; d < D_out_pool; ++d) {
                for (int h = 0; h < H_out_pool; ++h) {
                    for (int w = 0; w < W_out_pool; ++w) {
                        float max_val = -FLT_MAX;
                        for (int dd = 0; dd < 2; ++dd) {
                            for (int hh = 0; hh < 2; ++hh) {
                                for (int ww = 0; ww < 2; ++ww) {
                                    int src_d = d * 2 + dd;
                                    int src_h = h * 2 + hh;
                                    int src_w = w * 2 + ww;

                                    if (src_d < D_out_conv && src_h < H_out_conv && src_w < W_out_conv) {
                                        float val = conv_divide_max_out[n * C_out * D_out_conv * H_out_conv * W_out_conv +
                                                                       c * D_out_conv * H_out_conv * W_out_conv +
                                                                       src_d * H_out_conv * W_out_conv +
                                                                       src_h * W_out_conv +
                                                                       src_w];
                                        if (val > max_val) {
                                            max_val = val;
                                        }
                                    }
                                }
                            }
                        }
                        max_pooled_out[n * C_out * D_out_pool * H_out_pool * W_out_pool +
                                       c * D_out_pool * H_out_pool * W_out_pool +
                                       d * H_out_pool * W_out_pool +
                                       h * W_out_pool +
                                       w] = max_val;
                    }
                }
            }
        }
    }

    // GlobalAvgPool3d((1,1,1)) is equivalent to summing all elements and dividing by total elements
    // Since we are summing along a specific dimension, we need to adjust the output shape
    auto global_avg_pooled_out = torch::empty({N, C_out}, input.options());

    // Launch fused_globalavgpool_biasadd_sum_kernel
    const int block_size_2d = 256;
    const int num_blocks_x_sum = N;
    const int num_blocks_y_sum = C_out;
    dim3 grid_sum(num_blocks_x_sum, num_blocks_y_sum);
    fused_globalavgpool_biasadd_sum_kernel<<<grid_sum, block_size_2d>>>(
        max_pooled_out.data_ptr<float>(), bias.data_ptr<float>(), global_avg_pooled_out.data_ptr<float>(),
        N, C_out, D_out_pool, H_out_pool, W_out_pool, sum_dim
    );

    return global_avg_pooled_out;
}
"""

fused_ops = load_inline(
    name="fused_conv_divide_max_globalavgpool_biasadd_sum",
    cpp_sources=conv_divide_max_globalavgpool_biasadd_sum_cpp_source,
    functions=["fused_conv_divide_max_globalavgpool_biasadd_sum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        self.divisor = divisor
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim

        # Store the loaded inline extension
        self.fused_ops = fused_ops

    def forward(self, x):
        # Call the fused HIP kernel
        return self.fused_ops.fused_conv_divide_max_globalavgpool_biasadd_sum_hip(
            x, self.weight, self.divisor, self.bias, self.sum_dim
        )