import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_global_avg_pool_bias_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, fmaxf

__global__ void conv_transpose_global_avg_pool_bias_add_kernel(
    const float* input, const float* weight, const float* bias, float* output,
    int N, int C_in, int H_in, int W_in, int C_out, int K, int stride, int padding, int dilation) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        float total_sum = 0.0f;
        int count = 0;

        // Calculate output spatial dimensions for ConvTranspose2d
        int H_out = (H_in - 1) * stride - 2 * padding + (dilation * (K - 1)) + 1;
        int W_out = (W_in - 1) * stride - 2 * padding + (dilation * (K - 1)) + 1;

        // Iterate over input channels for dot product
        for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
            // Iterate over kernel elements
            for (int k_h = 0; k_h < K; ++k_h) {
                for (int k_w = 0; k_w < K; ++k_w) {
                    // Calculate input spatial coordinates (i, j) from output (n_idx, c_out_idx, h, w)
                    int i = (n_idx * H_out + k_h * dilation) / stride - padding;
                    int j = (n_idx * W_out + k_w * dilation) / stride - padding;

                    if (i >= 0 && i < H_in && j >= 0 && j < W_in) {
                        float input_val = input[n_idx * C_in * H_in * W_in + c_in_idx * H_in * W_in + i * W_in + j];
                        float weight_val = weight[c_out_idx * C_in * K * K + c_in_idx * K * K + k_h * K + k_w];
                        total_sum += input_val * weight_val;
                        count++;
                    }
                }
            }
        }

        // Global average pooling (mean)
        float mean_val = total_sum / (float)(C_in * K * K);

        // Add bias
        float bias_val = bias[c_out_idx];
        float final_val = mean_val + bias_val;

        output[n_idx * C_out + c_out_idx] = final_val;
    }
}

__global__ void logsumexp_kernel(const float* input, float* output, int N, int C_out) {
    int n_idx = blockIdx.x;

    if (n_idx < N) {
        // Shared memory for reduction (logsumexp requires max reduction followed by sum)
        extern __shared__ float s_data[];

        float thread_max_val = -INFINITY;
        for (int c_out_idx = threadIdx.x; c_out_idx < C_out; c_out_idx += blockDim.x) {
            thread_max_val = fmaxf(thread_max_val, input[n_idx * C_out + c_out_idx]);
        }

        s_data[threadIdx.x] = thread_max_val;
        __syncthreads();

        // Perform parallel reduction using shared memory to find max
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
            }
            __syncthreads();
        }

        float max_val = s_data[0]; // Max value for current batch item

        float thread_sum_exp_diff = 0.0f;
        for (int c_out_idx = threadIdx.x; c_out_idx < C_out; c_out_idx += blockDim.x) {
            thread_sum_exp_diff += expf(input[n_idx * C_out + c_out_idx] - max_val);
        }

        s_data[threadIdx.x] = thread_sum_exp_diff;
        __syncthreads();

        // Perform parallel reduction using shared memory to sum exponentials
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        output[n_idx] = max_val + logf(s_data[0]); // Final logsumexp result
    }
}

__global__ void sum_kernel(const float* input, float* output, int N, int C_out) {
    int n_idx = blockIdx.x;

    if (n_idx < N) {
        float thread_sum = 0.0f;
        for (int c_out_idx = threadIdx.x; c_out_idx < C_out; c_out_idx += blockDim.x) {
            thread_sum += input[n_idx * C_out + c_out_idx];
        }

        output[n_idx] = thread_sum;
    }
}

__global__ void multiply_scalar_kernel(const float* input, float* output, float scalar, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * scalar;
    }
}

torch::Tensor conv_transpose_global_avg_pool_bias_add_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    int stride, int padding, int dilation) {

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);
    auto K = weight.size(2); // Kernel size is square (K, K)

    auto output = torch::empty({N, C_out}, input.options());

    const int block_size_x = 256;
    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    conv_transpose_global_avg_pool_bias_add_kernel<<<dim3(num_blocks_x, num_blocks_y), block_size_x>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, K, stride, padding, dilation);

    return output;
}

torch::Tensor logsumexp_hip(torch::Tensor input) {
    auto N = input.size(0);
    auto C_out = input.size(1);

    auto output = torch::empty({N}, input.options());

    const int block_size = 256;
    const int num_blocks = N;

    // Allocate shared memory for reduction
    size_t shared_mem_bytes = block_size * sizeof(float);
    logsumexp_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C_out);

    return output;
}

torch::Tensor sum_hip(torch::Tensor input) {
    auto N = input.size(0);
    auto C_out = input.size(1);

    auto output = torch::empty({N}, input.options());

    const int block_size = 256;
    const int num_blocks = N;

    sum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(), N, C_out);

    return output;
}

torch::Tensor multiply_scalar_hip(torch::Tensor input, float scalar) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    multiply_scalar_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), scalar, size);

    return output;
}
"""

conv_transpose_global_avg_pool_bias_add = load_inline(
    name="conv_transpose_global_avg_pool_bias_add",
    cpp_sources=conv_transpose_global_avg_pool_bias_add_cpp_source,
    functions=[
        "conv_transpose_global_avg_pool_bias_add_hip",
        "logsumexp_hip",
        "sum_hip",
        "multiply_scalar_hip"
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize weights and bias for ConvTranspose2d
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size))
        self.bias = nn.Parameter(torch.randn(bias_shape))

        # Store the original stride, padding, dilation for ConvTranspose2d
        self.stride = 1
        self.padding = 0
        self.dilation = 1

        # Load custom HIP kernels
        self.conv_transpose_global_avg_pool_bias_add = conv_transpose_global_avg_pool_bias_add

    def forward(self, x):
        # Call the custom HIP kernel for ConvTranspose2d, Global Avg Pool, Bias Add
        x = self.conv_transpose_global_avg_pool_bias_add.conv_transpose_global_avg_pool_bias_add_hip(
            x, self.weight, self.bias, self.stride, self.padding, self.dilation
        )
        
        # Call the custom HIP kernel for LogSumExp
        x = self.conv_transpose_global_avg_pool_bias_add.logsumexp_hip(x)
        
        # Call the custom HIP kernel for Sum
        x = self.conv_transpose_global_avg_pool_bias_add.sum_hip(x)
        
        # Call the custom HIP kernel for Scalar Multiplication
        x = self.conv_transpose_global_avg_pool_bias_add.multiply_scalar_hip(x, 10.0)
        
        return x