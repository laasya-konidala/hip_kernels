import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

mean_reduction_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For 1.0f / N

// Kernel for mean reduction along dimension 1 (columns) for a 2D tensor.
// Each block processes one row (batch element) and performs a parallel reduction
// using shared memory to compute the mean of that row.
__global__ void mean_reduction_dim1_kernel(const float* x, float* out, int B, int D1, int D2) {
    // Each block is assigned to process one row (batch element)
    int b_idx = blockIdx.x; // Batch index

    if (b_idx < B) {
        // Each thread calculates a partial sum for its assigned elements in the current row.
        float thread_partial_sum = 0.0f;
        for (int d2_idx = threadIdx.x; d2_idx < D2; d2_idx += blockDim.x) {
            thread_partial_sum += x[b_idx * D1 * D2 + d2_idx];
        }

        // Use shared memory for reduction within the block.
        // The size of this shared memory array is passed via the kernel launch configuration.
        extern __shared__ float s_data[];
        s_data[threadIdx.x] = thread_partial_sum;
        __syncthreads(); // Ensure all partial sums are written to shared memory

        // Perform parallel reduction in shared memory to get the total sum for the row.
        // This reduction assumes blockDim.x is a power of 2 for optimal performance.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        // Only the first thread in the block writes the final result.
        if (threadIdx.x == 0) {
            float total_sum_for_row = s_data[0];
            // Calculate mean and write to output tensor.
            // The mean is total_sum_for_row / D2.
            // We use 1.0f / D2 to avoid a division operation per element.
            out[b_idx * D1] = total_sum_for_row * (1.0f / D2);
        }
    }
}

// C++ wrapper function to be called from PyTorch
torch::Tensor mean_reduction_dim1_hip(torch::Tensor x) {
    // Ensure input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get dimensions of the input tensor.
    // The input tensor is expected to be 3D (B, D1, D2).
    // We will perform reduction along dimension 1 (D1), which corresponds to columns.
    int B = x.size(0); // Batch size
    int D1 = x.size(1); // Dimension 1 (columns)
    int D2 = x.size(2); // Dimension 2 (rows)

    // Create an output tensor with the reduced dimension.
    // The output shape will be (B, D2).
    auto out = torch::zeros({B, D2}, x.options());

    // Calculate kernel launch parameters.
    // Each block processes one row (batch element).
    int num_blocks = B;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel.
    // The shared memory size is passed via the `shared_mem` argument.
    mean_reduction_dim1_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),     // Pointer to input data (B, D1, D2)
        out.data_ptr<float>(),    // Pointer to output data (B, D2)
        B,                       // Batch size
        D1,                      // Dimension 1 (columns)
        D2                        // Dimension 2 (rows)
    );

    return out;
}
"""

mean_reduction_dim1 = load_inline(
    name="mean_reduction_dim1",
    cpp_sources=mean_reduction_cpp_source,
    functions=["mean_reduction_dim1_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(Model, self).__init__()
        self.dim = dim
        # Store the loaded inline extension for mean reduction along dimension 1
        self.mean_reduction_dim1 = mean_reduction_dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Check if the requested dimension for reduction is 1 (columns)
        if self.dim == 1:
            # Call the custom HIP kernel for mean reduction along dimension 1
            return self.mean_reduction_dim1.mean_reduction_dim1_hip(x)
        else:
            # For other dimensions, fall back to PyTorch's implementation
            return torch.mean(x, dim=self.dim)