```python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff

__global__ void conv_transpose_sum_kernel(const float* input, const float* sum_weight, float* output,
                                         int N, int C, int D_out, int H_out, int W_out,
                                         int D_in, int H_in, int W_in,
                                         int K_d, int K_h, int K_w,
                                         int S_d, int S_h, int S_w,
                                         int P_d, int P_h, int P_w,
                                         int O_d, int O_h, int O_w) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int d_out_start = n_idx * C * D_out + c_idx * D_out;
        int d_in_start = n_idx * C * D_in + c_idx * D_in;

        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum_val = 0.0f;
                    int d_out_global = d_out * S_d - P_d + O_d;
                    int h_out_global = h_out * S_h - P_h + O_h;
                    int w_out_global = w_out * S_w - P_w + O_w;

                    for (int k_d = 0; k_d < K_d; ++k_d) {
                        for (int k_h = 0; k_h < K_h; ++k_h) {
                            for (int k_w = 0; k_w < K_w; ++k_w) {
                                int d_in = d_out_global + k_d;
                                int h_in = h_out_global + k_h;
                                int w_in = w_out_global + k_w;

                                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                    sum_val += input[d_in_start + d_in * H_in * W_in + h_in * W_in + w_in];
                                }
                            }
                        }
                    }
                    output[d_out_start + d_out * H_out * W_out + h_out * W_out + w_out] = sum_val + sum_weight[c_idx];
                }
            }
        }
    }
}

torch::Tensor conv_transpose_sum_hip(torch::Tensor input, torch::Tensor sum_weight,
                                     int N, int C, int D_out, int H_out, int W_out,
                                     int D_in, int H_in, int W_in,
                                     int K_d, int K_h, int K_w,
                                     int S_d, int S_h, int S_w,
                                     int P_d, int P_h, int P_w,
                                     int O_d, int O_h, int O_w) {
    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Example block size, can be tuned
    const int block_size_y = 16; // Example block size, can be tuned
    const int num_blocks_x = N;
    const int num_blocks_y = C;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x, block_size_y);

    conv_transpose_sum_kernel<<<grid, block>>>(
        input.data_ptr<float>(), sum_weight.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D_out, H_out, W_out,
        D_in, H_in, W_in,
        K_d, K_h, K_w,
        S_d, S_h, S_w,
        P_d, P_h, P_w,
        O_d, O_h, O_w
    );

    return output;
}
"""

layer_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

__global__ void layer_norm_kernel(const float* input, float* output,
                                  float* gamma, float* beta,
                                  int N, int C, int D, int H, int W,
                                  int norm_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        int c_idx = idx / (D * H * W);

        float mean_val = 0.0f;
        float var_val = 0.0f;
        int elements_per_channel = D * H * W;

        for (int i = 0; i < elements_per_channel; ++i) {
            mean_val += input[c_idx * elements_per_channel + i];
        }
        mean_val /= elements_per_channel;

        for (int i = 0; i < elements_per_channel; ++i) {
            float diff = input[c_idx * elements_per_channel + i] - mean_val;
            var_val += diff * diff;
        }
        var_val /= elements_per_channel;

        float std_dev_val = sqrtf(var_val);

        for (int i = 0; i < elements_per_channel; ++i) {
            float x = input[c_idx * elements_per_channel + i];
            output[c_idx * elements_per_channel + i] = gamma[c_idx] * ((x - mean_val) / std_dev_val) + beta[c_idx];
        }
    }
}

torch::Tensor layer_norm_hip(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, int norm_dim) {
    auto output = torch::empty_like(input);

    const int block_size = 256; // Example block size, can be tuned
    const int num_blocks = (input.numel() + block_size - 1) / block_size;

    layer_norm_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        input.size(0), input.size(1), input.size(2), input.size(3), input.size(4),
        norm_dim
    );

    return output;
}
"""

avg_pool_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void avg_pool_kernel(const float* input, float* output,
                                int N, int C, int D_out, int H_out, int W_out,
                                int D_in, int H_in, int W_in,
                                int K_d, int K_h, int K_w,
                                int S_d, int S_h, int S_w,
                                int P_d, int P_h, int P_w) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int d_out_start = n_idx * C * D_out + c_idx * D_out;
        int d_in_start = n_idx * C * D_in + c_idx * D_in;

        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum_val = 0.0f;
                    int count = 0;
                    for (int k_d = 0; k_d < K_d; ++k_d) {
                        for (int k_h = 0; k_h < K_h; ++k_h) {
                            for (int k_w = 0; k_w < K_w; ++k_w) {
                                int d_in = d_out * S_d - P_d + k_d;
                                int h_in = h_out * S_h - P_h + k_h;
                                int w_in = w_out * S_w - P_w + k_w;

                                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                    sum_val += input[d_in_start + d_in * H_in * W_in + h_in * W_in + w_in];
                                    count++;
                                }
                            }
                        }
                    }
                    output[d_out_start + d_out * H_out * W_out + h_out * W_out + w_out] = sum_val / count;
                }
            }
        }
    }
}

torch::Tensor avg_pool_hip(torch::Tensor input,
                           int N, int C, int D_out, int H_out, int W_out,
                           int D_in, int H_in, int W_in,
                           int K_d, int K_h, int K_w,
                           int S_d, int S_h, int S_w,
                           int P_d, int P_h, int P_w) {
    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Example block size, can be tuned
    const int block_size_y = 16; // Example block size, can be tuned
    const int num_blocks_x = N;
    const int num_blocks_y = C;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x, block_size_y);

    avg_pool_kernel<<<grid, block>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, D_out, H_out, W_out,
        D_in, H_in, W_in,
        K_d, K_h, K_w,
        S_d, S_h, S_w,
        P_d, P_h, P_w
    );

    return output;
}
"""

gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff

__global__ void gelu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * 0.5f * (1.0f + erff(input[idx] * M_SQRT1_2F));
    }
}

torch::Tensor gelu_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256; // Example block size, can be tuned
    const int num_blocks = (size + block_size - 1) / block_size;

    gelu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);

    return output;
}
"""

conv_transpose_sum = load_inline(
    name="conv_transpose_sum",
    cpp_sources=conv_transpose_sum_cpp_source,
    functions=["conv_transpose_sum_hip"],
    verbose=True,
)

layer_norm = load_inline(
    name="layer_norm",
    cpp_sources=layer_norm_cpp_source,
    functions=["layer_norm_hip"],
    verbose=True,
)

avg_pool = load_inline(
    name="avg_pool",
    cpp_sources=avg_pool_cpp_source,
    functions=["avg_pool_hip"],
    verbose=True,
)

gelu = load_inline(
    name="gelu",
    cpp_sources=gelu_cpp_source,
    functions=["gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, sum_weight, norm_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        
        # Store parameters for custom kernels
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.norm_shape = norm_shape
        self.pool_kernel_size = pool_kernel_size
        
        # Initialize weights and biases for conv_transpose and LayerNorm
        self.conv_transpose_weight = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        self.conv_transpose_bias = nn.Parameter(torch.zeros(out_channels))
        self.sum_weight = nn.Parameter(torch.tensor(sum_weight))
        self.gamma = nn.Parameter(torch.ones(norm_shape))
        self.beta = nn.Parameter(torch.zeros(norm_shape))
        
        # Calculate output shapes for custom kernels
        self.calculate_output_shapes()

        # Load custom kernels
        self.conv_transpose_sum_op = conv_transpose_sum
        self.layer_norm_op = layer_norm
        self.avg_pool_op = avg_pool
        self.gelu_op = gelu

    def calculate_output_shapes(self):
        # Calculate output shape for ConvTranspose3d
        N, C_in, D_in, H_in, W_in = 1, self.in_channels, 1, 1, 1 # Use dummy input shape (1, C_in, 1, 1, 1)
        dummy_input = torch.empty(N, C_in, D_in, H_in, W_in)
        dummy_output = nn.functional.conv_transpose3d(dummy_input, self.conv_transpose_weight, bias=self.conv_transpose_bias,
                                                     stride=self.stride, padding=self.padding, output_padding=self.output_padding)
        self.D_out, self.H_out, self.W_out = dummy_output.shape[2:]

        # Calculate output shape for AvgPool3d
        N, C_in, D_in, H_in, W_in = 1, self.out_channels, self.D_out, self.H_out, self.W_out # Use calculated output from conv_transpose
        dummy_input = torch.empty(N, C_in, D_in, H_in, W_in)
        dummy_output = nn.functional.avg_pool3d(dummy_input, kernel_size=self.pool_kernel_size)
        self.D_avg_out, self.H_avg_out, self.W_avg_out = dummy_output.shape[2:]

    def forward(self, x):
       