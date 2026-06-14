import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

frobenius_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void frobenius_norm_kernel(const float* x_ptr, float* norm_ptr, int total_elements) {
    extern __shared__ float s_data[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float thread_partial_sum = 0.0f;

    if (idx < total_elements) {
        float val = x_ptr[idx];
        thread_partial_sum = val * val;
    }

    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads();

    // Perform parallel reduction in shared memory
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Only the first thread in the block writes the final result
    if (threadIdx.x == 0) {
        float block_sum = s_data[0];
        float total_sum = block_sum;

        // If this is not the first block, add the partial sums from previous blocks
        // This is a simple linear reduction for multiple blocks.
        // It's not as efficient as a tree reduction, but works for this example.
        for (int b = 1; b < gridDim.x; ++b) {
            float other_block_partial_sum;
            int other_block_idx = b * blockDim.x;
            if (other_block_idx < total_elements) {
                other_block_partial_sum = x_ptr[other_block_idx] * x_ptr[other_block_idx];
            } else {
                other_block_partial_sum = 0.0f;
            }
            total_sum += other_block_partial_sum;
        }
        
        *norm_ptr = sqrtf(total_sum);
    }
}

__global__ void elementwise_divide_kernel(const float* x_ptr, float* out_ptr, float norm_val, int total_elements) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        out_ptr[idx] = x_ptr[idx] / norm_val;
    }
}

torch::Tensor frobenius_norm_hip(torch::Tensor x) {
    auto total_elements = x.numel();
    auto norm = torch::zeros(1, x.options());

    const int block_size = 256; // A common block size, power of 2 for reduction
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Allocate shared memory size dynamically based on block_size
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the kernel for Frobenius norm calculation
    // The gridDim.x is num_blocks, and each block has block_size threads.
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    frobenius_norm_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),
        norm.data_ptr<float>(),
        total_elements
    );

    // The norm tensor now contains the Frobenius norm.
    // We need to retrieve this scalar value from the GPU to use it in the division kernel.
    float norm_val_host = norm.item<float>();

    // Create an output tensor of the same shape and type as the input
    auto out = torch::empty_like(x);

    // Launch the kernel for element-wise division
    elementwise_divide_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        norm_val_host,
        total_elements
    );

    return out;
}
"""

frobenius_norm = load_inline(
    name="frobenius_norm",
    cpp_sources=frobenius_norm_cpp_source,
    functions=["frobenius_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs Frobenius norm normalization."""
    def __init__(self):
        super(ModelNew, self).__init__()
        self.frobenius_norm = frobenius_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.frobenius_norm.frobenius_norm_hip(x)

batch_size = 112
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2)
    return [x]

def get_init_inputs():
    return []