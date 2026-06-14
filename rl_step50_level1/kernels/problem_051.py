import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

argmax_dim1_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX
#include <cmath>   // For fmaxf

// Kernel for argmax over dimension 1 (columns) for a 2D tensor (N, M).
// Input tensor is of shape (N, M), output tensor is of shape (N).
// Each block processes one row (batch element) and performs a parallel reduction
// to find the maximum value and its index.
__global__ void argmax_dim1_kernel(const float* x, int* out, int N, int M) {
    // Each block is assigned to process one row (batch element)
    int n_idx = blockIdx.x; // Batch index

    if (n_idx < N) {
        // Each thread calculates a partial maximum and its index for its assigned elements.
        float thread_max_val = -FLT_MAX; // Initialize with a very small float value
        int thread_max_idx = -1;         // Initialize index

        // Calculate the starting column index for this thread
        int start_m_idx = threadIdx.x;
        // Stride is the total number of threads in the block
        int stride = blockDim.x;

        // Iterate over the assigned columns for this thread
        for (int m_idx = start_m_idx; m_idx < M; m_idx += stride) {
            float val = x[n_idx * M + m_idx];
            if (val > thread_max_val) {
                thread_max_val = val;
                thread_max_idx = m_idx;
            }
        }

        // Shared memory for reduction within the block.
        // The size of this array (s_max_vals) is passed via the kernel launch configuration.
        extern __shared__ float s_max_vals[];
        extern __shared__ int s_max_idxs[];

        // Store the thread's maximum value and index in shared memory
        s_max_vals[threadIdx.x] = thread_max_val;
        s_max_idxs[threadIdx.x] = thread_max_idx;
        __syncthreads(); // Ensure all threads have written their partial results to shared memory

        // Perform parallel reduction in shared memory to find the maximum value and its index
        // for the entire row.
        // This reduction assumes blockDim.x is a power of 2 for optimal performance.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                // Compare with another thread's result
                if (s_max_vals[threadIdx.x + s] > s_max_vals[threadIdx.x]) {
                    s_max_vals[threadIdx.x] = s_max_vals[threadIdx.x + s];
                    s_max_idxs[threadIdx.x] = s_max_idxs[threadIdx.x + s];
                }
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        // Only the first thread in the block writes the final result to global memory
        if (threadIdx.x == 0) {
            out[n_idx] = s_max_idxs[0];
        }
    }
}

// Python binding function that launches the HIP kernel
torch::Tensor argmax_dim1_hip(torch::Tensor x) {
    // Ensure input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get dimensions of the input tensor
    TORCH_CHECK(x.dim() == 2, "Input tensor must be 2-dimensional (N, M).");
    int N = x.size(0); // batch size
    int M = x.size(1); // dimension to argmax over (columns)

    // Create an output tensor of shape (N) to store the argmax indices
    auto out = torch::zeros({N}, x.options().dtype(torch::kInt));

    // Each block processes one row (batch element). So, the number of blocks equals N.
    int num_blocks = N;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction arrays
    // It needs to be block_size * sizeof(float) and block_size * sizeof(int)
    size_t shared_mem_bytes = block_size * (sizeof(float) + sizeof(int));

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    // It specifies the total amount of shared memory to allocate per block.
    hipLaunchKernelGGL(argmax_dim1_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       x.data_ptr<float>(),     // Pointer to input data (N, M)
                       out.data_ptr<int>(),    // Pointer to output data (N)
                       N, M                   // Dimensions passed to the kernel
    );

    return out;
}
"""

# Load the HIP kernel for argmax over dimension 1
argmax_dim1 = load_inline(
    name="argmax_dim1",
    cpp_sources=argmax_dim1_cpp_source,
    functions=["argmax_dim1_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(Model, self).__init__()
        self.dim = dim
        # Store the loaded HIP function for argmax over dimension 1
        if dim == 1:
            self.argmax_dim1_hip = argmax_dim1
        else:
            # For other dimensions, we'll use PyTorch's native implementation
            self.argmax_dim1_hip = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim == 1 and self.argmax_dim1_hip:
            # If dimension is 1 and we have a custom HIP kernel, use it
            return self.argmax_dim1_hip.argmax_dim1_hip(x)
        else:
            # For other dimensions or if no custom kernel is available, use PyTorch's native argmax
            return torch.argmax(x, dim=self.dim)