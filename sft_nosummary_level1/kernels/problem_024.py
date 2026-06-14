import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

log_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, fmaxf

__global__ void log_softmax_kernel(const float* x, float* out, int batch_size, int dim) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        // Shared memory for max reduction and sum reduction within the block
        extern __shared__ float s_data[];

        // --- Pass 1: Find max value along the dim dimension for numerical stability ---
        // Initialize thread_max_val with the smallest possible float value
        float thread_max_val = -FLT_MAX;
        for (int j = threadIdx.x; j < dim; j += blockDim.x) {
            thread_max_val = fmaxf(thread_max_val, x[batch_idx * dim + j]);
        }

        s_data[threadIdx.x] = thread_max_val;
        __syncthreads();

        // Perform parallel reduction in shared memory to find the maximum value for the current batch
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
            }
            __syncthreads();
        }

        float max_val = s_data[0]; // The maximum value for the current batch is now in s_data[0]

        // --- Pass 2: Compute sum of exponentials (denominator for softmax) ---
        float thread_sum_exp = 0.0f;
        for (int j = threadIdx.x; j < dim; j += blockDim.x) {
            thread_sum_exp += expf(x[batch_idx * dim + j] - max_val);
        }

        s_data[threadIdx.x] = thread_sum_exp; // Reuse shared memory for sum reduction
        __syncthreads();

        // Perform parallel reduction in shared memory to compute the sum of exponentials
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float sum_exp = s_data[0]; // The sum of exponentials for the current batch is now in s_data[0]

        // --- Pass 3: Compute final log_softmax output ---
        for (int j = threadIdx.x; j < dim; j += blockDim.x) {
            out[batch_idx * dim + j] = x[batch_idx * dim + j] - max_val - logf(sum_exp);
        }
    }
}

torch::Tensor log_softmax_hip(torch::Tensor x, int dim) {
    // Ensure input tensor is on CUDA device and is of float type
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type.");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32.");

    // Get dimensions of the input tensor
    auto shape = x.shape();
    int batch_size = shape[0];
    int dim_size = shape[1];

    // Create an empty output tensor on the same device as input
    auto out = torch::empty_like(x);

    const int block_size = 256; // A common and generally efficient block size
    const int num_blocks = batch_size; // One block per batch item

    // Calculate dynamic shared memory size required for the reduction
    // It needs to be at least block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    hipLaunchKernelGGL(log_softmax_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       shared_mem_bytes,
                       0, // stream 0 (default stream)
                       x.data_ptr<float>(),
                       out.data_ptr<float>(),
                       batch_size,
                       dim_size);

    return out;
}
"""

log_softmax = load_inline(
    name="log_softmax",
    cpp_sources=log_softmax_cpp_source,
    functions=["log_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.log_softmax_op = log_softmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_softmax_op.log_softmax_hip(x, self.dim)