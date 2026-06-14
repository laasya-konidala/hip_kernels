import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

sum_reduction_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void sum_reduction_kernel(const float* x, float* out, int N, int M) {
    // N is the dimension to reduce (e.g., dim2), M is the product of other dimensions (e.g., batch_size * dim1)
    // Each block processes a 'row' of size N and writes the sum to its corresponding 'row' in out.
    // out has shape (M, 1), x has shape (M, N).

    // Calculate the 'row' index this block is responsible for.
    int row_idx = blockIdx.x;

    // Calculate the starting index for this block in the input tensor.
    // This points to the first element of the 'row' to be processed.
    int start_idx = row_idx * N;

    // Dynamically allocated shared memory for reduction.
    // The size is blockDim.x * sizeof(float).
    extern __shared__ float s_data[];

    // Each thread calculates a partial sum for its assigned elements.
    float thread_partial_sum = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        thread_partial_sum += x[start_idx + i];
    }

    // Store the thread's partial sum in shared memory.
    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Ensure all threads have written their partial sums to shared memory.

    // Perform parallel reduction in shared memory.
    // This loop assumes blockDim.x is a power of 2 for optimal performance.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction.
    }

    // Only the first thread in the block writes the final sum to global memory.
    if (threadIdx.x == 0) {
        out[row_idx] = s_data[0];
    }
}

torch::Tensor sum_reduction_hip(torch::Tensor x, int dim) {
    // This function performs sum reduction over a specified dimension (dim) of the input tensor x.
    // It assumes x is a 2D tensor (M, N) and dim is the index of the dimension to reduce (0 or 1).
    // The reduction is performed along dimension N, and the output has shape (M, 1).

    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    x = x.contiguous();

    // Get the dimensions of the input tensor.
    // For a (batch_size, dim1, dim2) tensor, if dim=1, then M = batch_size * dim2, N = dim1.
    // If dim=2, then M = batch_size * dim1, N = dim2.
    int M, N;
    if (dim == 1) {
        M = x.size(0) * x.size(2); // batch_size * dim2
        N = x.size(1);             // dim1
    } else if (dim == 2) {
        M = x.size(0) * x.size(1); // batch_size * dim1
        N = x.size(2);             // dim2
    } else {
        // For other dimensions, PyTorch's native torch.sum handles them.
        // This kernel is specifically optimized for reduction over the second or third dimension.
        return torch.sum(x, dim=dim, keepdim=True);
    }

    // Create the output tensor with shape (M, 1).
    // The reduction results will be stored here.
    auto out = torch::zeros({M, 1}, x.options());

    // Define block and grid dimensions for the kernel launch.
    // Each block processes one 'row' of size N.
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction).
    const int num_blocks = M;   // One block per 'row' to be reduced.

    // Dynamically allocated shared memory size per block for the reduction array.
    // It needs to be block_size * sizeof(float).
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel.
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    sum_reduction_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),     // Pointer to the input data (M, N)
        out.data_ptr<float>(),    // Pointer to the output data (M, 1)
        N,                       // Dimension to reduce (size of the 'row')
        M                         // Number of 'rows' (batch_size * other_dim)
    );

    return out;
}
"""

sum_reduction = load_inline(
    name="sum_reduction",
    cpp_sources=sum_reduction_cpp_source,
    functions=["sum_reduction_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.sum_reduction = sum_reduction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The custom HIP kernel is specifically designed for reduction over the second or third dimension.
        # For other dimensions, we fall back to PyTorch's native implementation.
        if self.dim == 1 or self.dim == 2:
            return self.sum_reduction.sum_reduction_hip(x, self.dim)
        else:
            return torch.sum(x, dim=self.dim, keepdim=True)