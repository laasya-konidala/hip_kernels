import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_max_max_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void conv_transpose_kernel(const float* input, float* output,
                                      int N, int C_in, int D_in, int H_in, int W_in,
                                      int C_out, int D_out, int H_out, int W_out,
                                      int K, int S, int P) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum_val = 0.0f;
                    for (int k_d = 0; k_d < K; ++k_d) {
                        for (int k_h = 0; k_h < K; ++k_h) {
                            for (int k_w = 0; k_w < K; ++k_w) {
                                int d_in = d_out * S - P + k_d;
                                int h_in = h_out * S - P + k_h;
                                int w_in = w_out * S - P + k_w;

                                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                    int input_idx = n_idx * C_in * D_in * H_in * W_in +
                                                     c_idx * D_in * H_in * W_in +
                                                     d_in * H_in * W_in +
                                                     h_in * W_in +
                                                     w_in;
                                    sum_val += input[input_idx];
                                }
                            }
                        }
                    }
                    int output_idx = n_idx * C_out * D_out * H_out * W_out +
                                     c_idx * D_out * H_out * W_out +
                                     d_out * H_out * W_out +
                                     h_out * W_out +
                                     w_out;
                    output[output_idx] = sum_val;
                }
            }
        }
    }
}

__global__ void max_pool_kernel(const float* input, float* output,
                                int N, int C, int D_in, int H_in, int W_in,
                                int D_out, int H_out, int W_out,
                                int pool_size) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;
    int d_idx = blockIdx.z;

    if (n_idx < N && c_idx < C && d_idx < D_out) {
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float max_val = -FLT_MAX;
                for (int k_d = 0; k_d < pool_size; ++k_d) {
                    for (int k_h = 0; k_h < pool_size; ++k_h) {
                        for (int k_w = 0; k_w < pool_size; ++k_w) {
                            int d_in = d_idx * pool_size + k_d;
                            int h_in = h_out * pool_size + k_h;
                            int w_in = w_out * pool_size + k_w;

                            if (d_in < D_in && h_in < H_in && w_in < W_in) {
                                int input_idx = n_idx * C * D_in * H_in * W_in +
                                                 c_idx * D_in * H_in * W_in +
                                                 d_in * H_in * W_in +
                                                 h_in * W_in +
                                                 w_in;
                                max_val = fmaxf(max_val, input[input_idx]);
                            }
                        }
                    }
                }
                int output_idx = n_idx * C * D_out * H_out * W_out +
                                 c_idx * D_out * H_out * W_out +
                                 d_idx * H_out * W_out +
                                 w_out;
                output[output_idx] = max_val;
            }
        }
    }
}

__global__ void sum_dim1_kernel(const float* input, float* output,
                                int N, int C, int D, int H, int W) {
    int n_idx = blockIdx.x;
    int d_idx = blockIdx.y;
    int h_idx = blockIdx.z;

    if (n_idx < N && d_idx < D && h_idx < H) {
        for (int w_idx = 0; w_idx < W; ++w_idx) {
            float sum_val = 0.0f;
            for (int c_idx = 0; c_idx < C; ++c_idx) {
                int input_idx = n_idx * C * D * H * W +
                                 c_idx * D * H * W +
                                 d_idx * H * W +
                                 h_idx * W +
                                 w_idx;
                sum_val += input[input_idx];
            }
            int output_idx = n_idx * D * H * W +
                             d_idx * H * W +
                             h_idx * W +
                             w_idx;
            output[output_idx] = sum_val;
        }
    }
}

torch::Tensor conv_transpose_hip(torch::Tensor input, int C_out, int D_out, int H_out, int W_out,
                                  int K, int S, int P) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto D_in = input.size(2);
    auto H_in = input.size(3);
    auto W_in = input.size(4);

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    conv_transpose_kernel<<<dim3(num_blocks_x, num_blocks_y), dim3(block_size_x, block_size_y)>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        K, S, P);

    return output;
}

torch::Tensor max_pool_hip(torch::Tensor input, int pool_size) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto D_in = input.size(2);
    auto H_in = input.size(3);
    auto W_in = input.size(4);

    auto D_out = (D_in + pool_size - 1) / pool_size;
    auto H_out = (H_in + pool_size - 1) / pool_size;
    auto W_out = (W_in + pool_size - 1) / pool_size;

    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const int block_size_z = 4;
    const int num_blocks_x = N;
    const int num_blocks_y = C;
    const int num_blocks_z = D_out;

    max_pool_kernel<<<dim3(num_blocks_x, num_blocks_y, num_blocks_z), dim3(block_size_x, block_size_y, block_size_z)>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        pool_size);

    return output;
}

torch::Tensor sum_dim1_hip(torch::Tensor input) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto D = input.size(2);
    auto H = input.size(3);
    auto W = input.size(4);

    auto output = torch::empty({N, D, H, W}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const int block_size_z = 4;
    const int num_blocks_x = N;
    const int num_blocks_y = D;
    const int num_blocks_z = H;

    sum_dim1_kernel<<<dim3(num_blocks_x, num_blocks_y, num_blocks_z), dim3(block_size_x, block_size_y, block_size_z)>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D, H, W);

    return output;
}
"""

conv_transpose_max_max_sum = load_inline(
    name="conv_transpose_max_max_sum",
    cpp_sources=conv_transpose_max_max_sum_cpp_source,
    functions=["conv_transpose_hip", "max_pool_hip", "sum_dim1_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool1 = nn.MaxPool3d(kernel_size=2)
        self.max_pool2 = nn.MaxPool3d(kernel_size=3)
        
        # Store the custom HIP functions
        self.conv_transpose_hip = conv_transpose_max_max_sum.conv_transpose_hip
        self.max_pool_hip = conv_transpose_max_max_sum.max_pool_hip
        self.sum_dim1_hip = conv_transpose_max_max_sum.sum_dim1_hip

    def forward(self, x):
        # Use the custom HIP kernel for ConvTranspose3d
        x = self.conv_transpose_hip(x, self.conv_transpose.out_channels,
                                   self.conv_transpose.output_size(x)[2],
                                   self.conv_transpose.output_size(x)[3],
                                   self.conv_transpose.output_size(x)[4],
                                   self.conv_transpose.kernel_size[0],
                                   self.conv_transpose.stride[0],
                                   self.conv_transpose.padding[0])
        
        # Use the custom HIP kernel for MaxPool3d (first layer)
        x = self.max_pool_hip(x, 2)
        
        # Use the custom HIP kernel for MaxPool3d (second layer)
        x = self.max_pool_hip(x, 3)
        
        # Use the custom HIP kernel for sum along dimension 1
        x = self.sum_dim1_hip(x)
        
        return x