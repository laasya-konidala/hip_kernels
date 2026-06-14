import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# HIP kernel for global average pooling (mean along dimensions 2 and 3, keepdim=True)
global_avg_pool_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void global_avg_pool_kernel(const float* input, float* output, int N, int C, int H_in, int W_in) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C;

    if (idx < total_elements_out) {
        int c_idx = idx % C;
        int n_idx = idx / C;

        float sum = 0.0f;
        int total_elements_in_plane = H_in * W_in;

        // Calculate the starting index for the current N, C slice in the input tensor
        long long input_slice_offset = (long long)n_idx * C * H_in * W_in + (long long)c_idx * H_in * W_in;

        // Perform reduction to sum all elements in the H_in x W_in plane
        for (int i = 0; i < total_elements_in_plane; ++i) {
            sum += input[input_slice_offset + i];
        }

        float mean_val = sum / total_elements_in_plane;
        output[idx] = mean_val;
    }
}

// PyTorch wrapper for global_avg_pool_kernel
torch::Tensor global_avg_pool_hip(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Output tensor will have shape (N, C, 1, 1) as keepdim=True
    torch::Tensor output = torch::zeros({N, C, 1, 1}, input.options());

    // Launch the HIP kernel
    int total_elements_out = N * C;
    const int block_size = 256;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    global_avg_pool_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in
    );

    return output;
}
"""

# HIP kernel for element-wise bias addition (broadcasting bias of shape (C, 1, 1) to (N, C, H, W))
bias_add_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void bias_add_kernel(const float* input, const float* bias, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c_idx) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H*W)) % C;
        int c_idx = (idx / ((long long)H * W)) % C;

        output[idx] = input[idx] + bias[c_idx];
    }
}

// PyTorch wrapper for bias_add_kernel
torch::Tensor bias_add_hip(torch::Tensor input, torch::Tensor bias) {
    // Ensure inputs are on CUDA and are contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on CUDA device.");
    input = input.contiguous();
    bias = bias.contiguous();

    // Get dimensions of the input tensor (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Bias tensor is expected to be (C, 1, 1)
    TORCH_CHECK(bias.size(0) == C, "Bias channel dimension must match input channel dimension.");
    TORCH_CHECK(bias.size(1) == 1, "Bias height dimension must be 1 for broadcasting.");
    TORCH_CHECK(bias.size(2) == 1, "Bias width dimension must be 1 for broadcasting.");

    // Output tensor will have the same shape as input
    torch::Tensor output = torch::zeros_like(input);

    // Launch the HIP kernel
    int total_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    bias_add_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

# HIP kernel for log-sum-exp reduction along dimension 1 (C), keepdim=True
logsumexp_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, logf, fmaxf

// Shared memory reduction function for log-sum-exp
// This function assumes a power-of-2 block size.
// It performs a parallel reduction using shared memory.
__device__ float block_reduce_logsumexp(float val) {
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = val;
    __syncthreads();

    // Perform parallel reduction in shared memory
    // This reduction assumes a block size that is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = logf(expf(s_data[threadIdx.x]) + expf(s_data[threadIdx.x + s]));
        }
        __syncthreads();
    }

    return s_data[0];
}

__global__ void logsumexp_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * H * W;

    if (idx < total_elements_out) {
        // Calculate the starting index for the current N, H, W slice in the input tensor
        // The input tensor is NCHW, so the offset for (n, h, w) is:
        // n * (C*H*W) + h * W + w
        long long input_slice_offset = (long long)idx * C;

        // Shared memory for reduction (size = block_size * sizeof(float))
        extern __shared__ float s_data[];

        // Find the maximum value in the current C-slice for numerical stability
        float max_val = -INFINITY;
        for (int c = 0; c < C; ++c) {
            max_val = fmaxf(max_val, input[input_slice_offset + c]);
        }

        // Calculate the sum of exponentials (exp(x - max_val)) for the current C-slice
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            sum_exp += expf(input[input_slice_offset + c] - max_val);
        }

        // Calculate log-sum-exp: log(sum_exp) + max_val
        float result = logf(sum_exp) + max_val;
        
        // Store the result in the output tensor (N, 1, H, W)
        // The output index for (n, h, w) is: n * (1*H*W) + h * W + w
        // Since the channel dimension is 1, the index simplifies to idx.
        output[idx] = result;
    }
}

// PyTorch wrapper for logsumexp_kernel
torch::Tensor logsumexp_hip(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Output tensor will have shape (N, 1, H, W) as keepdim=True
    torch::Tensor output = torch::zeros({N, 1, H, W}, input.options());

    // Launch the HIP kernel
    int total_elements_out = N * H * W;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    // Dynamically allocated shared memory size for block_reduce_logsumexp
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    logsumexp_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

# HIP kernel for sum reduction along dimensions 2 and 3 (H and W), keepdim=False
sum_hw_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

// Shared memory reduction function for sum
// This function assumes a power-of-2 block size.
// It performs a parallel reduction using shared memory.
__device__ float block_reduce_sum(float val) {
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = val;
    __syncthreads();

    // Perform parallel reduction in shared memory
    // This reduction assumes a block size that is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    return s_data[0];
}

__global__ void sum_hw_kernel(const float* input, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C;

    if (idx < total_elements_out) {
        // Calculate the starting index for the current N, C slice in the input tensor
        // The input tensor is NCHW, so the offset for (n, c) is:
        // n * (C*H*W) + c * (H*W)
        long long input_slice_offset = (long long)idx * H * W;

        // Shared memory for reduction (size = block_size * sizeof(float))
        extern __shared__ float s_data[];

        // Perform reduction to sum all elements in the H x W plane
        float thread_partial_sum = 0.0f;
        for (int i = 0; i < H * W; ++i) {
            thread_partial_sum += input[input_slice_offset + i];
        }

        // Use shared memory reduction to sum the partial sums from all threads
        float block_total_sum = block_reduce_sum(thread_partial_sum);

        // Store the result in the output tensor (N, C)
        // The output index for (n, c) is: n * C + c
        // Since the spatial dimensions are reduced, the index simplifies to idx.
        output[idx] = block_total_sum;
    }
}

// PyTorch wrapper for sum_hw_kernel
torch::Tensor sum_hw_hip(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Output tensor will have shape (N, C) as keepdim=False
    torch::Tensor output = torch::zeros({N, C}, input.options());

    // Launch the HIP kernel
    int total_elements_out = N * C;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    // Dynamically allocated shared memory size for block_reduce_sum
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    sum_hw_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

# HIP kernel for element-wise multiplication by a scalar (10.0)
scalar_multiply_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void scalar_multiply_kernel(const float* input, float* output, int size, float scalar) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input[idx] * scalar;
    }
}

// PyTorch wrapper for scalar_multiply_kernel
torch::Tensor scalar_multiply_hip(torch::Tensor input, float scalar) {
    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be