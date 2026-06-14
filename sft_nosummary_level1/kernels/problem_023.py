import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf

__global__ void softmax_kernel(const float* x, float* out, int batch_size, int num_features) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        // Shared memory for max reduction and sum reduction within the block
        extern __shared__ float s_data[];

        // --- Pass 1: Find max value for numerical stability ---
        // Initialize thread_max_val with the smallest possible float value
        float thread_max_val = -FLT_MAX;
        for (int col_idx = threadIdx.x; col_idx < num_features; col_idx += blockDim.x) {
            thread_max_val = fmaxf(thread_max_val, x[batch_idx * num_features + col_idx]);
        }

        s_data[threadIdx.x] = thread_max_val;
        __syncthreads();

        // Perform parallel reduction using shared memory to find the maximum value for the row.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
            }
            __syncthreads();
        }

        float max_val = s_data[0]; // The maximum value for the current batch_idx row

        // --- Pass 2: Compute exponentials and partial sums ---
        float thread_sum_exp = 0.0f;
        for (int col_idx = threadIdx.x; col_idx < num_features; col_idx += blockDim.x) {
            float val = x[batch_idx * num_features + col_idx] - max_val;
            float exp_val = expf(val);
            out[batch_idx * num_features + col_idx] = exp_val; // Store intermediate exp results in out
            thread_sum_exp += exp_val;
        }

        s_data[threadIdx.x] = thread_sum_exp;
        __syncthreads();

        // Perform parallel reduction using shared memory to compute the sum of exponentials for the row.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float sum_exp = s_data[0]; // The sum of exponentials for the current batch_idx row

        // --- Pass 3: Normalize exponentials ---
        for (int col_idx = threadIdx.x; col_idx < num_features; col_idx += blockDim.x) {
            out[batch_idx * num_features + col_idx] /= sum_exp;
        }
    }
}

torch::Tensor softmax_hip(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto batch_size = x.size(0);
    auto num_features = x.size(1);
    auto out = torch::empty_like(x);

    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    const int num_blocks = batch_size;

    // Dynamically allocated shared memory size per block for the reduction array
    size_t shared_mem_bytes = block_size * sizeof(float);

    hipLaunchKernelGGL(softmax_kernel, dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0, x.data_ptr<float>(), out.data_ptr<float>(), batch_size, num_features);
    hipGetLastError(); // Check for any errors during kernel launch

    return out;
}
"""

softmax_op = load_inline(
    name="softmax_op",
    cpp_sources=softmax_cpp_source,
    functions=["softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.softmax_op = softmax_op

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.softmax_op.softmax_hip(x)