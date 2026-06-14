import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

__global__ void conv3d_hardswish_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int K_d, int K_h, int K_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int d_out_start = n_idx * C_out * D_out * H_out * W_out + c_out_idx * D_out * H_out * W_out;
        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum = 0.0f;
                    int total_elements = K_d * K_h * K_w * C_in;
                    for (int k_d = 0; k_d < K_d; ++k_d) {
                        for (int k_h = 0; k_h < K_h; ++k_h) {
                            for (int k_w = 0; k_w < K_w; ++k_w) {
                                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                                    int d_in = d_out * stride_d - padding_d + k_d * dilation_d;
                                    int h_in = h_out * stride_h - padding_h + k_h * dilation_h;
                                    int w_in = w_out * stride_w - padding_w + k_w * dilation_w;

                                    if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                        int input_idx = n_idx * C_in * D_in * H_in * W_in +
                                                        c_in_idx * D_in * H_in * W_in +
                                                        d_in * H_in * W_in + h_in * W_in + w_in;
                                        int weight_idx = c_out_idx * C_in * K_d * K_h * K_w +
                                                         c_in_idx * K_d * K_h * K_w +
                                                         k_d * K_h * K_w + k_h * K_w + k_w;
                                        sum += input[input_idx] * weight[weight_idx];
                                    }
                                }
                            }
                        }
                    }
                    float val = sum / total_elements;
                    // HardSwish: x * clamp((x + 3) / 6, 0, 1)
                    float clamped_val = fmaxf(0.0f, fminf(1.0f, (val + 3.0f) / 6.0f));
                    output[d_out_start + d_out * H_out * W_out + h_out * W_out + w_out] = val * clamped_val;
                }
            }
        }
    }
}

torch::Tensor conv3d_hardswish_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    // Calculate output dimensions
    int D_out = (D_in + 2 * padding_d - K_d * dilation_d) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - K_h * dilation_h) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - K_w * dilation_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const int block_size_x = 256;
    const int block_size_y = 1;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    hipLaunchKernelGGL(conv3d_hardswish_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size_x, block_size_y),
                       0, 0,
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, D_out, H_out, W_out,
                       K_d, K_h, K_w,
                       stride_d, stride_h, stride_w,
                       padding_d, padding_h, padding_w,
                       dilation_d, dilation_h, dilation_w);

    return output;
}
"""

conv3d_hardswish = load_inline(
    name="conv3d_hardswish",
    cpp_sources=conv3d_hardswish_cpp_source,
    functions=["conv3d_hardswish_hip"],
    verbose=True,
)

group_norm_mean_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

__global__ void group_norm_mean_kernel(
    const float* input,
    float* output,
    float* mean_out,
    int N, int C, int D, int H, int W,
    int num_groups) {

    int n_idx = blockIdx.x;
    int g_idx = blockIdx.y;

    if (n_idx < N && g_idx < num_groups) {
        int C_per_group = C / num_groups;
        int c_start = g_idx * C_per_group;

        float total_sum = 0.0f;
        float total_sq_sum = 0.0f;
        int total_elements = D * H * W * C_per_group;

        for (int c_idx = c_start; c_idx < c_start + C_per_group; ++c_idx) {
            int channel_offset = n_idx * C * D * H * W + c_idx * D * H * W;
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        float val = input[channel_offset + d * H * W + h * W + w];
                        total_sum += val;
                        total_sq_sum += val * val;
                    }
                }
            }
        }

        float mean_val = total_sum / total_elements;
        float std_dev_val = sqrtf(total_sq_sum / total_elements - mean_val * mean_val);

        // Store mean and std_dev for normalization
        int mean_idx = n_idx * num_groups + g_idx;
        mean_out[mean_idx] = mean_val;
        // Placeholder for std_dev, not used in final output but needed for normalization logic
        // mean_out[mean_idx + num_groups] = std_dev_val;

        // Apply GroupNorm: (x - mean) / std_dev
        for (int c_idx = c_start; c_idx < c_start + C_per_group; ++c_idx) {
            int channel_offset = n_idx * C * D * H * W + c_idx * D * H * W;
            for (int d = 0; d < D; ++d) {
                for (int h = 0; h < H; ++h) {
                    for (int w = 0; w < W; ++w) {
                        float val = input[channel_offset + d * H * W + h * W + w];
                        output[channel_offset + d * H * W + h * W + w] = (val - mean_val) / std_dev_val;
                    }
                }
            }
        }
    }
}

__global__ void mean_pooling_kernel(
    const float* input,
    float* output,
    int N, int C, int D, int H, int W) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int spatial_elements = D * H * W;
        float total_sum = 0.0f;

        int channel_offset = n_idx * C * D * H * W + c_idx * D * H * W;
        for (int i = 0; i < spatial_elements; ++i) {
            total_sum += input[channel_offset + i];
        }

        output[n_idx * C + c_idx] = total_sum / spatial_elements;
    }
}

torch::Tensor group_norm_mean_hip(torch::Tensor input, int num_groups) {
    // Ensure tensor is on the same device and is contiguous
    input = input.contiguous();

    // Get dimensions from input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty_like(input);
    auto mean_out = torch::empty({N, num_groups}, input.options());

    const int block_size_x = 256;
    const int block_size_y = 1;
    const int num_blocks_x = N;
    const int num_blocks_y = num_groups;

    hipLaunchKernelGGL(group_norm_mean_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size_x, block_size_y),
                       0, 0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       mean_out.data_ptr<float>(),
                       N, C, D, H, W,
                       num_groups);

    return output;
}

torch::Tensor mean_pooling_hip(torch::Tensor input) {
    // Ensure tensor is on the same device and is contiguous
    input = input.contiguous();

    // Get dimensions from input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C}, input.options());

    const int block_size_x = 256;
    const int block_size_y = 1;
    const int num_blocks_x = N;
    const int num_blocks_y = C;

    hipLaunchKernelGGL(mean_pooling_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size_x, block_size_y),
                       0, 0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C, D, H, W);

    return output;
}
"""

group_norm_mean = load_inline(
    name="group_norm_mean",
    cpp_sources=group_norm_mean_cpp_source,
    functions=["group_norm_mean_hip", "mean_pooling_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias)
        self.group_norm_mean = group_norm_mean
        self.num_groups = num_groups

    def forward(self, x):
        # Perform Conv3D and HardSwish activation in a single kernel
        x = conv3d_hardswish.conv3d_hardswish_hip(x, self.conv.weight, self.conv.stride[0], self.conv.stride[1], self.conv.stride[2],
                                                 self.conv.padding[0], self.conv.padding[1], self.conv.padding[2],
                                                 self.conv.dilation[0], self.conv.dilation[1], self.conv.dilation[2])
        
        # If bias is present, add it
        if self.conv.bias is not None:
            x = x + self.conv.bias.view(1, -1, 1, 1, 1)

        # Perform GroupNorm and then Mean pooling
        x = self.group_norm_mean.group_norm_mean_hip(x, self.num_groups)
        x = self.group_norm_mean.mean_pooling_hip(x)
        
        return x