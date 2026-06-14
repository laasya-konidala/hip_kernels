import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_max_subtract_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, fmaxf

// GELU approximation using erf
__device__ float gelu_approx(float x) {
    return 0.5f * x * (1.0f + erff(x / sqrtf(2.0f)));
}

__global__ void gemm_max_subtract_gelu_kernel(
    const float* A, const float* B, float* C,
    int M, int K, int N,
    int max_dim, float* mean_out) {

    // Block and thread indices for shared memory reduction
    int block_idx_x = blockIdx.x;
    int block_idx_y = blockIdx.y;
    int thread_idx_x = threadIdx.x;
    int thread_idx_y = threadIdx.y;

    // Shared memory for reduction (mean calculation)
    extern __shared__ float s_data[];

    // Calculate global row and column indices for the output matrix C
    int row_C = block_idx_y * blockDim.y + thread_idx_y;
    int col_C = block_idx_x * blockDim.x + thread_idx_x;

    // Check bounds for output matrix C
    if (row_C < M && col_C < N) {
        float thread_sum = 0.0f;
        float thread_max_val = -FLT_MAX; // Initialize with a very small float value

        // Perform GEMM and find max value for the current row (for max reduction)
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            float a_val = A[row_C * K + k_idx];
            float b_val = B[k_idx * N + col_C];
            thread_sum += a_val * b_val;
            thread_max_val = fmaxf(thread_max_val, a_val * b_val);
        }

        // Store the max value in shared memory for reduction
        s_data[thread_idx_y * blockDim.x + thread_idx_x] = thread_max_val;
        __syncthreads();

        // Perform parallel reduction in shared memory to find the maximum value
        // This reduction assumes blockDim.x is a power of 2 for optimal performance
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (thread_idx_x < s) {
                s_data[thread_idx_y * blockDim.x + thread_idx_x] =
                    fmaxf(s_data[thread_idx_y * blockDim.x + thread_idx_x],
                         s_data[thread_idx_y * blockDim.x + thread_idx_x + s]);
            }
            __syncthreads();
        }

        // Only the first thread in the block processes the final result for max reduction
        if (thread_idx_x == 0) {
            float max_val = s_data[thread_idx_y * blockDim.x];
            C[row_C * N + col_C] = max_val;
        }

        // Store the sum for mean calculation in shared memory
        s_data[thread_idx_y * blockDim.x + thread_idx_x] = thread_sum;
        __syncthreads();

        // Perform parallel reduction in shared memory to calculate the mean
        // This reduction assumes blockDim.x is a power of 2 for optimal performance
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (thread_idx_x < s) {
                s_data[thread_idx_y * blockDim.x + thread_idx_x] +=
                    s_data[thread_idx_y * blockDim.x + thread_idx_x + s];
            }
            __syncthreads();
        }

        // Only the first thread in the block processes the final result for mean reduction
        if (thread_idx_x == 0) {
            float sum_val = s_data[thread_idx_y * blockDim.x];
            float mean_val = sum_val / K;
            mean_out[row_C] = mean_val;
        }
    }
}

__global__ void subtract_mean_and_gelu_kernel(
    const float* max_vals, const float* means, float* out,
    int M, int N) {

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float val = max_vals[row * N + col];
        float mean_val = means[row];
        val = val - mean_val;
        val = gelu_approx(val);
        out[row * N + col] = val;
    }
}

torch::Tensor gemm_max_subtract_gelu_hip(torch::Tensor A, torch::Tensor B, int max_dim) {
    // Ensure inputs are on CUDA device
    A = A.to(torch::kCUDA);
    B = B.to(torch::kCUDA);

    // Get dimensions from input tensors
    int M = A.size(0); // batch_size
    int K = A.size(1); // in_features
    int N = B.size(1); // out_features

    // Create output tensors
    auto C = torch::empty({M, N}, A.options());
    auto mean_out = torch::empty({M}, A.options());

    // Define block and grid dimensions for GEMM and reduction kernel
    const int block_size_x = 32; // Common choice for x-dimension (e.g., 32 threads per block)
    const int block_size_y = 32; // Common choice for y-dimension (e.g., 32 threads per block)
    const int num_blocks_x = (N + block_size_x - 1) / block_size_x;
    const int num_blocks_y = (M + block_size_y - 1) / block_size_y;

    // Allocate shared memory size for reduction (max and mean)
    // It needs to be at least block_size_x * block_size_y * sizeof(float)
    size_t shared_mem_bytes = block_size_x * block_size_y * sizeof(float);

    // Launch the GEMM, max, and mean kernel
    hipLaunchKernelGGL(gemm_max_subtract_gelu_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size_x, block_size_y),
                       shared_mem_bytes,
                       0, // stream 0 (default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N,
                       max_dim,
                       mean_out.data_ptr<float>());

    // Create output tensor for the final GELU result
    auto out = torch::empty({M, N}, A.options());

    // Launch the subtract mean and GELU kernel
    hipLaunchKernelGGL(subtract_mean_and_gelu_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size_x, block_size_y),
                       0, // No shared memory needed for this kernel
                       0, // stream 0 (default stream)
                       C.data_ptr<float>(),
                       mean_out.data_ptr<float>(),
                       out.data_ptr<float>(),
                       M, N);

    return out;
}
"""

gemm_max_subtract_gelu = load_inline(
    name="gemm_max_subtract_gelu",
    cpp_sources=gemm_max_subtract_gelu_cpp_source,
    functions=["gemm_max_subtract_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, max_dim):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        self.max_dim = max_dim
        self.custom_op = gemm_max_subtract_gelu

    def forward(self, x):
        # Ensure input tensor is on CUDA device
        if not x.is_cuda:
            x = x.cuda()

        # Perform the GEMM operation
        x = self.gemm(x)

        # Call the custom HIP kernel for max, subtract, and GELU
        return self.custom_op.gemm_max_subtract_gelu_hip(x, torch.ones(x.size(1), 1).cuda(), self.max_dim)