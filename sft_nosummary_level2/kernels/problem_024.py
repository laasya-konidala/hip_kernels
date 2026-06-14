```python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_min_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX
#include <cmath>   // For expf, fmaxf

// Kernel for 3D convolution (NCDHW format)
__global__ void conv3d_kernel(const float* input, const float* weight, float* output,
                             int N, int C_in, int D_in, int H_in, int W_in,
                             int C_out, int D_out, int H_out, int W_out,
                             int K_d, int K_h, int K_w, int stride_d, int stride_h, int stride_w,
                             int pad_d, int pad_h, int pad_w) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int d_out_start = n_idx * C_out * D_out * H_out * W_out + c_out_idx * D_out * H_out * W_out;
        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    int current_output_idx = d_out_start + d_out * H_out * W_out + h_out * W_out + w_out;
                    float sum = 0.0f;
                    for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                        for (int k_d = 0; k_d < K_d; ++k_d) {
                            for (int k_h = 0; k_h < K_h; ++k_h) {
                                for (int k_w = 0; k_w < K_w; ++k_w) {
                                    int d_in = d_out * stride_d - pad_d + k_d;
                                    int h_in = h_out * stride_h - pad_h + k_h;
                                    int w_in = w_out * stride_w - pad_w + k_w;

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
                    output[current_output_idx] = sum;
                }
            }
        }
    }
}

// Kernel for minimum reduction along a specific dimension (NCDHW format)
__global__ void min_reduce_kernel(const float* input, float* output,
                                 int N, int C, int D_in, int H_in, W_in,
                                 int D_out, int H_out, int W_out, int reduce_dim) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int base_output_idx = n_idx * C * D_out * H_out * W_out + c_idx * D_out * H_out * W_out;
        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    int current_output_idx = base_output_idx + d_out * H_out * W_out + h_out * W_out + w_out;
                    float current_min = FLT_MAX;
                    int input_stride = C * D_in * H_in * W_in;

                    switch (reduce_dim) {
                        case 0: { // Reduce along N
                            for (int n_in = 0; n_in < N; ++n_in) {
                                int input_idx = n_in * input_stride + c_idx * D_in * H_in * W_in +
                                                d_out * H_in * W_in + h_out * W_in + w_out;
                                current_min = fminf(current_min, input[input_idx]);
                            }
                            break;
                        }
                        case 1: { // Reduce along C
                            for (int c_in = 0; c_in < C; ++c_in) {
                                int input_idx = n_idx * input_stride + c_in * D_in * H_in * W_in +
                                                d_out * H_in * W_in + h_out * W_in + w_out;
                                current_min = fminf(current_min, input[input_idx]);
                            }
                            break;
                        }
                        case 2: { // Reduce along D
                            for (int d_in = 0; d_in < D_in; ++d_in) {
                                int input_idx = n_idx * input_stride + c_idx * D_in * H_in * W_in +
                                                d_in * H_in * W_in + h_out * W_in + w_out;
                                current_min = fminf(current_min, input[input_idx]);
                            }
                            break;
                        }
                        case 3: { // Reduce along H
                            for (int h_in = 0; h_in < H_in; ++h_in) {
                                int input_idx = n_idx * input_stride + c_idx * D_in * H_in * W_in +
                                                d_out * H_in * W_in + h_in * W_in + w_out;
                                current_min = fminf(current_min, input[input_idx]);
                            }
                            break;
                        }
                        case 4: { // Reduce along W
                            for (int w_in = 0; w_in < W_in; ++w_in) {
                                int input_idx = n_idx * input_stride + c_idx * D_in * H_in * W_in +
                                                d_out * H_in * W_in + h_out * W_in + w_in;
                                current_min = fminf(current_min, input[input_idx]);
                            }
                            break;
                        }
                    }
                    output[current_output_idx] = current_min;
                }
            }
        }
    }
}

// Kernel for softmax along a specific dimension (NCDHW format)
__global__ void softmax_kernel(const float* input, float* output,
                               int N, int C, int D, int H, int W, int softmax_dim) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int base_input_idx = n_idx * C * D * H * W + c_idx * D * H * W;
        int base_output_idx = n_idx * C * D * H * W + c_idx * D * H * W;

        float max_val = -FLT_MAX;
        float sum_exp = 0.0f;

        // Find max value for numerical stability
        for (int d = 0; d < D; ++d) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    int current_idx = base_input_idx + d * H * W + h * W + w;
                    max_val = fmaxf(max_val, input[current_idx]);
                }
            }
        }

        // Calculate sum of exponentials
        for (int d = 0; d < D; ++d) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    int current_idx = base_input_idx + d * H * W + h * W + w;
                    sum_exp += expf(input[current_idx] - max_val);
                }
            }
        }

        // Calculate softmax
        for (int d = 0; d < D; ++d) {
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    int current_idx = base_input_idx + d * H * W + h * W + w;
                    output[base_output_idx + d * H * W + h * W + w] = expf(input[current_idx] - max_val) / sum_exp;
                }
            }
        }
    }
}

// PyTorch wrapper for 3D convolution kernel
torch::Tensor conv3d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride_d, int stride_h, int stride_w,
                         int pad_d, int pad_h, int pad_w) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    int D_out = (D_in - K_d + 2 * pad_d) / stride_d + 1;
    int H_out = (H_in - K_h + 2 * pad_h) / stride_h + 1;
    int W_out = (W_in - K_w + 2 * pad_w) / stride_w + 1;

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;
    dim3 grid(num_blocks_x, num_blocks_y);

    conv3d_kernel<<<grid, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in, C_out, D_out, H_out, W_out,
        K_d, K_h, K_w, stride_d, stride_h, stride_w, pad_d, pad_h, pad_w
    );

    return output;
}

// PyTorch wrapper for minimum reduction kernel
torch::Tensor min_reduce_hip(torch::Tensor input, int reduce_dim) {
    // Ensure tensor is on the device and is contiguous
    input = input.contiguous();

    // Get dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions based on reduction
    int D_out = (reduce_dim == 2) ? 1 : D_in;
    int H_out = (reduce_dim == 3) ? 1 : H_in;
    int W_out = (reduce_dim == 4) ? 1 : W_in;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int num_blocks_x = N;
    const int num_blocks_y = C;
    dim3 grid(num_blocks_x, num_blocks_y);

    min_reduce_kernel<<<grid, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D_in, H_in, W_in, D_out, H_out, W_out, reduce_dim
    );

    return output;
}

// PyTorch wrapper for softmax kernel
torch::Tensor softmax_hip(torch::Tensor input, int softmax_dim) {
    // Ensure tensor is on the device and is contiguous
    input = input.contiguous();

    // Get dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    auto output = torch::empty({N, C, D, H, W}, input.options());

    const int block_size = 256;
    const int num_blocks_x = N;
    const int num_blocks_y = C;
    dim3 grid(num_blocks_x, num_blocks_y);

    softmax_kernel<<<grid, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D, H, W, softmax_dim
    );

    return output;
}
"""

conv3d_min_softmax = load_inline(
    name="conv3d_min_softmax",
    cpp_sources=conv3d_min_softmax_cpp_source,
    functions=["conv3d_hip", "min_reduce_hip", "softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.dim = dim
        self.conv3d_op = conv3d_min_softmax.conv3d_hip
        self.min_reduce_op = conv3d_min_softmax.min_reduce_hip
        self.softmax_op = conv3d_min_softmax.softmax_hip

    def forward(self, x):
        # Perform 3D convolution
        x = self.conv(x)
        
        # Perform minimum reduction along the specified dimension
        # Adjust input dimensions for min_reduce_op
        input_for_min = x
        if self.dim == 0:
            input_for_min = x.permute(0, 1, 2, 3, 4) # NCDHW (already in this format)
        elif self.dim ==