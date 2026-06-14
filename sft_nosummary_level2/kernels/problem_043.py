import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_maxpool_logsumexp_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For logf, expf, fmaxf
#include <limits> // For std::numeric_limits

__global__ void fused_conv3d_maxpool_logsumexp_relu_kernel(
    const float* conv_in,
    float* conv_out,
    const float* maxpool_in,
    float* maxpool_out,
    const float* logsumexp_in,
    float* logsumexp_out,
    const float* relu_in,
    float* relu_out,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding,
    int maxpool_kernel_size, int maxpool_stride) {

    // Conv3d Kernel
    int n_idx = blockIdx.x;
    if (n_idx < N) {
        for (int c_out_idx = 0; c_out_idx < C_out; ++c_out_idx) {
            for (int d_out_idx = 0; d_out_idx < D_out; ++d_out_idx) {
                for (int h_out_idx = 0; h_out_idx < H_out; ++h_out_idx) {
                    for (int w_out_idx = 0; w_out_idx < W_out; ++w_out_idx) {
                        float sum = 0.0f;
                        for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                            for (int k_d = 0; k_d < kernel_size; ++k_d) {
                                for (int k_h = 0; k_h < kernel_size; ++k_h) {
                                    for (int k_w = 0; k_w < kernel_size; ++k_w) {
                                        int d_in_idx = d_out_idx * stride + k_d - padding;
                                        int h_in_idx = h_out_idx * stride + k_h - padding;
                                        int w_in_idx = w_out_idx * stride + k_w - padding;

                                        if (d_in_idx >= 0 && d_in_idx < D_in &&
                                            h_in_idx >= 0 && h_in_idx < H_in &&
                                            w_in_idx >= 0 && w_in_idx < W_in) {
                                            int conv_in_idx = n_idx * C_in * D_in * H_in * W_in +
                                                              c_in_idx * D_in * H_in * W_in +
                                                              d_in_idx * H_in * W_in +
                                                              h_in_idx * W_in +
                                                              w_in_idx;
                                            sum += conv_in[conv_in_idx];
                                        }
                                    }
                                }
                            }
                        }
                        int conv_out_idx = n_idx * C_out * D_out * H_out * W_out +
                                           c_out_idx * D_out * H_out * W_out +
                                           d_out_idx * H_out * W_out +
                                           h_out_idx * W_out +
                                           w_out_idx;
                        conv_out[conv_out_idx] = sum;
                    }
                }
            }
        }
    }

    // MaxPool3d Kernel (assuming kernel_size = stride)
    n_idx = blockIdx.y;
    if (n_idx < N) {
        for (int c_idx = 0; c_idx < C_out; ++c_idx) {
            for (int d_out_idx = 0; d_out_idx < D_out; ++d_out_idx) {
                for (int h_out_idx = 0; h_out_idx < H_out; ++h_out_idx) {
                    for (int w_out_idx = 0; w_out_idx < W_out; ++w_out_idx) {
                        float max_val = std::numeric_limits<float>::lowest();
                        for (int k_d = 0; k_d < maxpool_kernel_size; ++k_d) {
                            for (int k_h = 0; k_h < maxpool_kernel_size; ++k_h) {
                                for (int k_w = 0; k_w < maxpool_kernel_size; ++k_w) {
                                    int d_in_idx = d_out_idx * maxpool_stride + k_d;
                                    int h_in_idx = h_out_idx * maxpool_stride + k_h;
                                    int w_in_idx = w_out_idx * maxpool_stride + k_w;

                                    if (d_in_idx < D_out && h_in_idx < H_out && w_in_idx < W_out) {
                                        int maxpool_in_idx = n_idx * C_out * D_out * H_out * W_out +
                                                             c_idx * D_out * H_out * W_out +
                                                             d_in_idx * H_out * W_out +
                                                             h_in_idx * W_out +
                                                             w_in_idx;
                                        max_val = fmaxf(max_val, maxpool_in[maxpool_in_idx]);
                                    }
                                }
                            }
                        }
                        int maxpool_out_idx = n_idx * C_out * D_out * H_out * W_out +
                                              c_idx * D_out * H_out * W_out +
                                              d_out_idx * H_out * W_out +
                                              h_out_idx * W_out +
                                              w_out_idx;
                        maxpool_out[maxpool_out_idx] = max_val;
                    }
                }
            }
        }
    }

    // LogSumExp Kernel (dim=1, keepdim=True)
    n_idx = blockIdx.z;
    if (n_idx < N) {
        for (int d_idx = 0; d_idx < D_out; ++d_idx) {
            for (int h_idx = 0; h_idx < H_out; ++h_idx) {
                for (int w_idx = 0; w_idx < W_out; ++w_idx) {
                    float max_val = std::numeric_limits<float>::lowest();
                    for (int c_idx = 0; c_idx < C_out; ++c_idx) {
                        int logsumexp_in_idx = n_idx * C_out * D_out * H_out * W_out +
                                               c_idx * D_out * H_out * W_out +
                                               d_idx * H_out * W_out +
                                               h_idx * W_out +
                                               w_idx;
                        max_val = fmaxf(max_val, logsumexp_in[logsumexp_in_idx]);
                    }

                    float sum_exp_diff = 0.0f;
                    for (int c_idx = 0; c_idx < C_out; ++c_idx) {
                        int logsumexp_in_idx = n_idx * C_out * D_out * H_out * W_out +
                                               c_idx * D_out * H_out * W_out +
                                               d_idx * H_out * W_out +
                                               h_idx * W_out +
                                               w_idx;
                        sum_exp_diff += expf(logsumexp_in[logsumexp_in_idx] - max_val);
                    }

                    int logsumexp_out_idx = n_idx * D_out * H_out * W_out +
                                             d_idx * H_out * W_out +
                                             h_idx * W_out +
                                             w_idx;
                    logsumexp_out[logsumexp_out_idx] = logf(sum_exp_diff) + max_val;
                }
            }
        }
    }

    // ReLU Kernel
    n_idx = blockIdx.w;
    if (n_idx < N) {
        for (int d_idx = 0; d_idx < D_out; ++d_idx) {
            for (int h_idx = 0; h_idx < H_out; ++h_idx) {
                for (int w_idx = 0; w_idx < W_out; ++w_idx) {
                    int relu_in_idx = n_idx * D_out * H_out * W_out +
                                       d_idx * H_out * W_out +
                                       h_idx * W_out +
                                       w_idx;
                    relu_out[relu_in_idx] = fmaxf(0.0f, relu_in[relu_in_idx]);
                }
            }
        }
    }
}

torch::Tensor fused_conv3d_maxpool_logsumexp_relu_hip(
    torch::Tensor conv_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding,
    int maxpool_kernel_size, int maxpool_stride) {

    auto N = conv_in.size(0);
    auto C_in = conv_in.size(1);
    auto D_in = conv_in.size(2);
    auto H_in = conv_in.size(3);
    auto W_in = conv_in.size(4);

    auto conv_out = torch::empty({N, C_out, D_out, H_out, W_out}, conv_in.options());
    auto maxpool_out = torch::empty({N, C_out, D_out, H_out, W_out}, conv_in.options());
    auto logsumexp_in = torch::empty({N, C_out, D_out, H_out, W_out}, conv_in.options());
    auto logsumexp_out = torch::empty({N, D_out, H_out, W_out}, conv_in.options());
    auto relu_in = torch::empty({N, D_out, H_out, W_out}, conv_in.options());
    auto relu_out = torch::empty({N, D_out, H_out, W_out}, conv_in.options());

    const int block_size = 256;
    const int num_blocks_conv = N;
    const int num_blocks_maxpool = N;
    const int num_blocks_logsumexp = N;
    const int num_blocks_relu = N;

    hipLaunchKernelGGL(fused_conv3d_maxpool_logsumexp_relu_kernel,
                       dim3(num_blocks_conv, num_blocks_maxpool, num_blocks_logsumexp, num_blocks_relu),
                       dim3(block_size),
                       0,
                       0,
                       conv_in.data_ptr<float>(),
                       conv_out.data_ptr<float>(),
                       maxpool_out.data_ptr<float>(),
                       maxpool_out.data_ptr<float>(),
                       logsumexp_in.data_ptr<float>(),
                       logsumexp_out.data_ptr<float>(),
                       relu_in.data_ptr<float>(),
                       relu_out.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, D_out, H_out, W_out,
                       kernel_size, stride, padding,
                       maxpool_kernel_size, maxpool_stride);

    return relu_out;
}
"""

fused_ops = load_inline(
    name="fused_conv3d_maxpool_logsumexp_relu",
    cpp_sources=conv3d_maxpool_logsumexp_relu_cpp_source,
    functions=["fused_conv3d_maxpool_logsumexp_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.max_pool = nn.MaxPool3d(kernel_size=2, stride=2)
        self.fused_ops = fused_ops

        # Store the output shapes for the fused kernel
        self.conv_out_shape = None
        self.maxpool_out_shape = None
        self.logsumexp_out_shape = None

    def forward(self, x):
        # Perform the convolution operation
        x = self.conv(x)
        self.conv_out_shape = x.shape

        # Perform the max pooling operation
        x = self.max_pool(x)
        self.maxpool_out_shape = x.shape

        # Call the fused HIP kernel for logsumexp and relu
        if self.conv_out_shape is not None and self.maxpool_out_shape is not None:
            # Ensure the shapes are correctly passed to the fused kernel
            C_out = self.conv_out_shape[1]
            D_out = self.conv_out_shape[2]
            H_out = self.conv_out_shape[3]
            W_out = self.conv_out_shape[4]

            maxpool_kernel_size = self.max_pool.kernel_size
            maxpool_stride = self.max_pool.stride

            return self.fused_ops.fused_conv3d_maxpool_logsumexp_relu_hip(
                x,
                C_out, D_out, H_out, W_out,
                self.conv.kernel_size, self.conv.stride, self.conv.padding,
                maxpool_kernel_size, maxpool_stride
            )
        else:
            raise RuntimeError("Output shapes not determined during forward pass.")