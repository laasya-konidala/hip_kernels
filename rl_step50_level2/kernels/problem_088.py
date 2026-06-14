import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# GEMM kernel
gemm_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block index
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Thread index within the block
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Global row and column for the current C element
    int C_global_row = blockRow * blockDim.y + threadRow;
    int C_global_col = blockCol * blockDim.x + threadCol;

    // Accumulator for the C[C_global_row][C_global_col] element
    float Cvalue = 0.0f;

    // Each thread computes one element of the C matrix.
    // C[C_global_row][C_global_col] is the dot product of
    // A[C_global_row][k] and B[k][C_global_col] for k from 0 to K-1.
    if (C_global_row < M && C_global_col < N) {
        for (int k = 0; k < K; ++k) {
            // A is M x K, B is K x N
            // A[C_global_row][k] is A[C_global_row * K + k]
            // B[k][C_global_col] is B[k * N + C_global_col]
            Cvalue += A[C_global_row * K + k] * B[k * N + C_global_col];
        }
        C[C_global_row * N + C_global_col] = Cvalue;
    }
}

torch::Tensor gemm_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0); // rows of A
    int K = A.size(1); // cols of A, rows of B
    int N = B.size(1); // cols of B

    // Create the output tensor C with shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 16x16 thread block is a common choice for matrix multiplication
    const int BLOCK_SIZE_X = 16; // Threads per block in X dimension
    const int BLOCK_SIZE_Y = 16; // Threads per block in Y dimension

    dim3 block_dim(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid_dim(
        (N + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, // Number of blocks in X
        (M + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y  // Number of blocks in Y
    );

    // Launch the HIP kernel
    hipLaunchKernelGGL(gemm_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N);

    return C;
}
"""

# Group Normalization kernel
group_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

__global__ void group_norm_kernel(const float* x, const float* gamma, const float* beta, float* out,
                                   int N, int C, int H, int W, int G) {
    // Each block processes one group.
    // blockIdx.x ranges from 0 to G-1.
    int group_idx = blockIdx.x;

    // Calculate the starting channel for this group
    int start_channel = group_idx * (C / G);
    // Calculate the ending channel for this group (exclusive)
    int end_channel = start_channel + (C / G);

    // Each thread processes one element in the current group.
    // The total number of elements in one group is (H * W).
    int total_elements_in_group = H * W;
    int idx_in_group = blockIdx.y * blockDim.x + threadIdx.x;

    if (idx_in_group < total_elements_in_group) {
        // Calculate the global spatial index (h, w) for the current element
        int w = idx_in_group % W;
        int h = idx_in_group / W;

        // For each channel in the current group, calculate mean and variance
        // for the spatial dimensions (H, W).
        float mean_val = 0.0f;
        float variance_val = 0.0f;

        // Loop through channels in the current group
        for (int c = start_channel; c < end_channel; ++c) {
            // Calculate the linear index for the current (n, c, h, w) element
            // Assuming NCHW format
            int linear_idx = c * H * W + h * W + w;

            mean_val += x[linear_idx];
            variance_val += x[linear_idx] * x[linear_idx];
        }

        // Normalize by the number of channels in the group
        float num_channels_in_group = end_channel - start_channel;
        mean_val /= num_channels_in_group;
        variance_val /= num_channels_in_group;

        // Calculate standard deviation (epsilon is typically a small constant, e.g., 1e-5)
        const float epsilon = 1e-5f;
        float std_dev_val = sqrtf(variance_val - mean_val * mean_val + epsilon);

        // Now, perform normalization, scaling, and shifting for each channel in the group
        for (int c = start_channel; c < end_channel; ++c) {
            int linear_idx = c * H * W + h * W + w;
            float normalized_val = (x[linear_idx] - mean_val) / std_dev_val;
            
            // Apply affine transformation (gamma and beta are per-channel)
            // Assuming gamma and beta are 1D tensors of size C
            out[linear_idx] = normalized_val * gamma[c] + beta[c];
        }
    }
}

torch::Tensor group_norm_hip(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int G) {
    // Ensure tensors are on the same device and are contiguous
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    // Get dimensions from the input tensor x (N, C, H, W)
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    // Create the output tensor with the same shape and options as x
    auto out = torch::zeros_like(x);

    // Define block and grid dimensions for kernel launch
    // Each block will process one group.
    // The number of blocks in the Y dimension (spatial elements per group) is calculated.
    const int BLOCK_SIZE_X = 256; // Threads per block
    int total_elements_in_group = H * W;
    int num_blocks_y = (total_elements_in_group + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X;

    dim3 block_dim(BLOCK_SIZE_X);
    dim3 grid_dim(G, num_blocks_y); // G blocks for groups, num_blocks_y for spatial elements

    // Launch the HIP kernel
    hipLaunchKernelGGL(group_norm_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       x.data_ptr<float>(),
                       gamma.data_ptr<float>(),
                       beta.data_ptr<float>(),
                       out.data_ptr<float>(),
                       N, C, H, W, G);

    return out;
}
"""

# Swish kernel
swish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf

__global__ void swish_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Swish(x) = x * sigmoid(x) = x * (1 / (1 + exp(-x)))
        float val = x[idx];
        float sigmoid_val = 1.0f / (1.0f + expf(-val));
        out[idx] = val * sigmoid_val;
    }
}

torch::Tensor swish_hip(torch::Tensor x) {
    // Ensure the tensor is on the same device and is contiguous
    x = x.contiguous();

    // Get the total number of elements
    int size = x.numel();

    // Create the output tensor with the same shape and options as x
    auto out = torch::zeros_like(x);

    // Define block and grid dimensions for kernel launch
    const int BLOCK_SIZE = 256; // Threads per block
    int num_blocks = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    dim3 block_dim(BLOCK_SIZE);
    dim3 grid_dim(num_blocks);

    // Launch the HIP kernel
    hipLaunchKernelGGL(swish_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       x.data_ptr<float>(),
                       out.data_ptr<float>(),
                       size);

    return out;
}
"""

# Element-wise Multiplication kernel
elementwise_mul_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void elementwise_mul_kernel(const float* x, const float* y, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] * y[idx];
    }
}

torch::Tensor elementwise_mul_hip(torch::Tensor x, torch::Tensor y) {
    // Ensure tensors are on the same device and are contiguous
    x = x.contiguous();
    y = y.contiguous();

    // Get the total number of elements
    int size = x.numel();

    // Create the output tensor with the same shape and options as x
    auto out = torch::zeros_like(x);

    // Define block and grid dimensions for kernel launch
    const int BLOCK_SIZE = 256; // Threads per block
    int num_blocks = (size + BLOCK_SIZE - 1) / BLOCK_SIZE;

    dim3 block_dim(BLOCK_SIZE);
    dim3 grid_dim(num_blocks);

    // Launch the HIP kernel
    hipLaunchKernelGGL(elementwise_mul_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       x.data_ptr<float>(),
                       y.data_ptr<float>(),
                       out.data_ptr<float>(),
                       size);

    return out;
}
"""

# Load the custom HIP kernels
gemm = load_inline(
    name="gemm",
    cpp_sources=gemm_cpp_source,
    functions=["gemm_hip"],
    verbose=True,
)

group_norm = load_inline(
    name="group_norm",
    cpp_sources=group_norm_cpp_source,
    functions=["group_norm_hip"],
    verbose=True,
)

swish = load_inline(
    name="swish",
    cpp_sources=swish_cpp_source,
    functions=["swish_hip"],
    verbose=True,
)

elementwise_mul = load_inline(
    name="elementwise_mul",
    cpp_sources=elementwise_mul_cpp_source,
    functions=["elementwise_mul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM, GroupNorm, Swish, Multiply, and Swish operations
    using custom HIP kernels.
    """
    def __init__(self, in_features, out_features, num_groups, multiply_weight_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Initialize gamma and beta for GroupNorm and move them to the GPU
        # GroupNorm in PyTorch expects parameters of shape (num_channels)
        self.gamma = nn.Parameter(torch.ones(out_features)).cuda()
        self.beta = nn.Parameter(torch.zeros(out_features)).cuda()
        # Initialize the multiply_weight parameter and move it to the GPU
        self.multiply_weight = nn.Parameter(torch.randn(multiply_weight_shape)).cuda()
        
        # Store references to the loaded HIP functions
        self.gemm_hip = gemm.gemm_hip
        self.group_norm_hip = group_norm.group_norm_hip
        self.swish_hip = swish.swish_hip
        self.elementwise_mul_hip = elementwise_mul.elementwise_mul_hip
        
        # Store the number of groups for GroupNorm
        self.num_groups = num_groups

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. GEMM: (batch_size, in_features) -> (batch_size, out_features)
        # The weights of the linear layer (self.gemm.weight) are (out_features, in_features)
        # We need to transpose them to (in_features, out_features) for the gemm_hip kernel
        # which expects the weights in row-major order (C-style).
        x = self.gemm_hip(x, self.gemm.weight.t())

        # 2. Group Normalization: (batch_size, out_features) -> (batch_size, out_features)
        # PyTorch's GroupNorm expects input in (N, C, H, W) format.
        # Since x is (batch_size, out_features), we