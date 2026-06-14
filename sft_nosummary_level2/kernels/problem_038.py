import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_avg_pool_clamp_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

__global__ void conv_transpose_avg_pool_clamp_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding,
    int pool_kernel_size, float clamp_min, float clamp_max) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum = 0.0f;
                    int valid_elements = 0;

                    // Calculate input indices for transposed convolution
                    for (int k_d = 0; k_d < kernel_size; ++k_d) {
                        for (int k_h = 0; k_h < kernel_size; ++k_h) {
                            for (int k_w = 0; k_w < kernel_size; ++k_w) {
                                int d_in = d_out * stride - padding + k_d;
                                int h_in = h_out * stride - padding + k_h;
                                int w_in = w_out * stride - padding + k_w;

                                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                    int input_idx = n_idx * C_in * D_in * H_in * W_in +
                                                    c_idx * D_in * H_in * W_in +
                                                    d_in * H_in * W_in +
                                                    h_in * W_in +
                                                    w_in;
                                    int weight_idx = c_idx * C_in * kernel_size * kernel_size * kernel_size +
                                                     c_idx * kernel_size * kernel_size * kernel_size +
                                                     k_d * kernel_size * kernel_size +
                                                     k_h * kernel_size +
                                                     k_w;
                                    sum += input[input_idx] * weight[weight_idx];
                                    ++valid_elements;
                                }
                            }
                        }
                    }

                    if (valid_elements > 0) {
                        sum /= valid_elements;
                    }

                    if (bias != nullptr) {
                        int bias_idx = c_idx;
                        sum += bias[bias_idx];
                    }

                    // Clamp operation
                    sum = fmaxf(clamp_min, fminf(sum, clamp_max));

                    // Store result
                    int output_idx = n_idx * C_out * D_out * H_out * W_out +
                                     c_idx * D_out * H_out * W_out +
                                     d_out * H_out * W_out +
                                     h_out * W_out +
                                     w_out;
                    output[output_idx] = sum;
                }
            }
        }
    }
}

torch::Tensor conv_transpose_avg_pool_clamp_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding,
    int pool_kernel_size, float clamp_min, float clamp_max) {

    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const int block_size_x = 256;
    const int block_size_y = 1;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x, block_size_y);

    conv_transpose_avg_pool_clamp_kernel<<<grid, block>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.defined() ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(), N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, output_padding,
        pool_kernel_size, clamp_min, clamp_max);

    return output;
}
"""

conv_transpose_avg_pool_clamp = load_inline(
    name="conv_transpose_avg_pool_clamp",
    cpp_sources=conv_transpose_avg_pool_clamp_cpp_source,
    functions=["conv_transpose_avg_pool_clamp_hip"],
    verbose=True,
)

softmax_multiply_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf

__global__ void softmax_multiply_kernel(
    const float* input, const float* scale,
    float* output, int N, int C, int D, int H, int W) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        long long total_elements_per_channel = (long long)D * H * W;
        long long channel_offset = (long long)n_idx * C * total_elements_per_channel + (long long)c_idx * total_elements_per_channel;

        // Shared memory for reduction (sum_exp)
        extern __shared__ float s_sum_exp[];

        float thread_partial_sum_exp = 0.0f;
        for (long long i = threadIdx.x; i < total_elements_per_channel; i += blockDim.x) {
            float val = input[channel_offset + i];
            thread_partial_sum_exp += expf(val);
        }

        s_sum_exp[threadIdx.x] = thread_partial_sum_exp;
        __syncthreads();

        // Perform parallel reduction in shared memory to get total sum_exp for the channel
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_sum_exp[threadIdx.x] += s_sum_exp[threadIdx.x + s];
            }
            __syncthreads();
        }

        float total_sum_exp = s_sum_exp[0]; // Only thread 0 has the final sum_exp, but all threads can access it

        for (long long i = threadIdx.x; i < total_elements_per_channel; i += blockDim.x) {
            float val = input[channel_offset + i];
            float softmax_val = expf(val) / total_sum_exp;
            output[channel_offset + i] = softmax_val * scale[c_idx];
        }
    }
}

torch::Tensor softmax_multiply_hip(torch::Tensor input, torch::Tensor scale, int N, int C, int D, int H, int W) {
    auto output = torch::empty_like(input);

    const int block_size_x = 256;
    const int block_size_y = 1;
    const int num_blocks_x = N;
    const int num_blocks_y = C;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x, block_size_y);

    // Allocate shared memory for reduction (sum_exp)
    size_t shared_mem_bytes = block_size_x * sizeof(float);
    hipLaunchKernelGGL(softmax_multiply_kernel, grid, block, shared_mem_bytes, 0)(
        input.data_ptr<float>(), scale.data_ptr<float>(),
        output.data_ptr<float>(), N, C, D, H, W);

    return output;
}
"""

softmax_multiply = load_inline(
    name="softmax_multiply",
    cpp_sources=softmax_multiply_cpp_source,
    functions=["softmax_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, pool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.avg_pool = nn.AvgPool3d(pool_kernel_size)
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding)
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.scale = nn.Parameter(torch.ones(1, out_channels, 1, 1, 1))

        # Store weights and biases for the custom kernel
        self.conv_transpose_weight = self.conv_transpose.weight
        self.conv_transpose_bias = self.conv_transpose.bias

        # Load custom HIP kernels
        self.conv_transpose_avg_pool_clamp = conv_transpose_avg_pool_clamp
        self.softmax_multiply = softmax_multiply

    def forward(self, x):
        # Perform average pooling
        x = self.avg_pool(x)

        # Get dimensions for the custom kernel
        N, C_in, D_in, H_in, W_in = x.shape
        C_out = self.conv_transpose.out_channels
        D_out, H_out, W_out = self.conv_transpose._output_padding((D_in, H_in, W_in), stride=(self.conv_transpose.stride,), padding=(self.conv_transpose.padding,), output_size=None)

        # Call custom HIP kernel for transposed convolution, average pooling, and clamping
        x = self.conv_transpose_avg_pool_clamp.conv_transpose_avg_pool_clamp_hip(
            x, self.conv_transpose_weight, self.conv_transpose_bias,
            N, C_in, D_in, H_in, W_in,
            C_out, D_out, H_out, W_out,
            self.conv_transpose.kernel_size[0], self.conv_transpose.stride[0], self.conv_transpose.padding[0], self.conv_transpose.output_padding[0],
            self.avg_pool.kernel_size, self.clamp_min, self.clamp_max
        )

        # Reshape for softmax
        b, c, d, h, w = x.shape
        x = x.view(b, c, -1)

        # Call custom HIP kernel for softmax and multiplication by scale
        x = self.softmax_multiply.softmax_multiply_hip(x, self.scale, b, c, d, h, w)

        # Reshape back to original spatial dimensions
        x = x.view(b, c, d, h, w)
        return x