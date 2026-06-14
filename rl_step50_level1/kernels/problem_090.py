import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

cumprod_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, logf

// Helper function to calculate the product of elements in an array
// This function is used to compute the product of elements along a specific dimension.
__device__ float array_product(const float* arr, int size) {
    float product = 1.0f;
    for (int i = 0; i < size; ++i) {
        product *= arr[i];
    }
    return product;
}

// Kernel for cumulative product along dimension 1 (columns) for a 2D tensor.
// This kernel assumes the input tensor is 2D (N, M).
// It computes the cumulative product for each row (N) independently.
__global__ void cumprod_dim1_kernel(const float* input, float* output, int N, int M) {
    // Each block processes one row (batch element).
    int n_idx = blockIdx.x; // Batch index

    if (n_idx < N) {
        // Offset to the start of the current row in global memory.
        // Each row has M elements.
        long long row_offset = (long long)n_idx * M;

        // Shared memory for block-wide reduction.
        // The size is blockDim.x, which is typically 256.
        extern __shared__ float s_data[];

        // Each thread processes multiple elements within its assigned row.
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            // Global index for the current element.
            long long global_idx = row_offset + m_idx;

            float current_val = input[global_idx];

            // If m_idx is 0, the cumulative product is just the current value.
            // Otherwise, it's the product of the current value and the previous cumulative product.
            float cumprod_val = (m_idx == 0) ? current_val : current_val * output[global_idx - 1];

            // Store the computed cumulative product in shared memory.
            // This is a temporary storage for reduction.
            s_data[threadIdx.x] = cumprod_val;
            __syncthreads(); // Ensure all threads have written to shared memory before reduction begins.

            // Perform parallel reduction in shared memory to compute the final cumulative product
            // for the current element.
            // This reduction assumes blockDim.x is a power of 2.
            for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
                if (threadIdx.x < s) {
                    s_data[threadIdx.x] *= s_data[threadIdx.x + s];
                }
                __syncthreads(); // Synchronize after each step of reduction.
            }

            // Only the first thread in the block writes the final result for the current row.
            if (threadIdx.x == 0) {
                output[global_idx] = s_data[0];
            }
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel for cumulative product along dimension 1.
torch::Tensor cumprod_dim1_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is of float32 type.
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32.");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional for this kernel (N, M).");

    // Get dimensions of the input tensor.
    int N = input.size(0); // Batch size
    int M = input.size(1); // Number of elements per batch item

    // Create an empty output tensor on the CUDA device with the same shape and data type as the input.
    torch::Tensor output = torch::empty_like(input);

    // Each block processes one row (batch element). So, the number of blocks equals N.
    int num_blocks = N;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction).

    // Dynamically allocated shared memory size per block for the reduction array.
    // It needs to be block_size * sizeof(float).
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel.
    // The gridDim is (num_blocks, 1, 1), and the blockDim is (block_size, 1, 1).
    // The shared_mem_bytes argument provides the size of dynamically allocated shared memory.
    cumprod_dim1_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N,                          // Batch size
        M                            // Number of elements per batch item
    );

    return output;
}
"""

cumprod = load_inline(
    name="cumprod_dim1",
    cpp_sources=cumprod_cpp_source,
    functions=["cumprod_dim1_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.cumprod_dim1 = cumprod

    def forward(self, x):
        if self.dim == 1 and x.dim() == 2:
            # If the dimension is 1 and the input tensor is 2D, use the custom HIP kernel.
            return self.cumprod_dim1.cumprod_dim1_hip(x)
        else:
            # For other dimensions or tensor shapes, fall back to PyTorch's implementation.
            return torch.cumprod(x, dim=self.dim)

# Define input dimensions and parameters
batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [torch.rand(batch_size, *input_shape)]

def get_init_inputs():
    return [dim]