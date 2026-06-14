import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

sum_reduction_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void sum_reduction_kernel(const float* x, float* out, int N, int M, int reduce_dim) {
    // N is the size of the dimension before reduce_dim
    // M is the size of the dimension after reduce_dim
    // reduce_dim is the dimension to reduce over (0-indexed)

    // Each block processes one row (N dimension) and one column (M dimension)
    int n_idx = blockIdx.y;
    int m_idx = blockIdx.x;

    if (n_idx < N && m_idx < M) {
        // Shared memory for reduction within the block
        extern __shared__ float s_sum[];

        float thread_partial_sum = 0.0f;
        int total_elements_in_reduce_dim = (reduce_dim == 0) ? N : M;

        // Calculate the base index for the current thread in the reduce_dim
        int base_idx = (reduce_dim == 0) ? n_idx * M + m_idx : n_idx + m_idx * N;

        // Perform first-level parallel reduction over the reduce_dim
        for (int i = threadIdx.x; i < total_elements_in_reduce_dim; i += blockDim.x) {
            thread_partial_sum += x[base_idx + i * ((reduce_dim == 0) ? 1 : N)];
        }

        s_sum[threadIdx.x] = thread_partial_sum;
        __syncthreads();

        // Perform second-level reduction using shared memory
        // This loop assumes blockDim.x is a power of 2 for optimal performance
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Only the first thread in the block writes the final result
        if (threadIdx.x == 0) {
            out[n_idx * M + m_idx] = s_sum[0];
        }
    }
}

torch::Tensor sum_reduction_hip(torch::Tensor x, int reduce_dim) {
    // Ensure input is on CUDA device
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get dimensions of the input tensor
    auto input_shape = x.sizes();
    int N, M;

    if (reduce_dim == 0) {
        N = input_shape[0];
        M = input_shape[1] * input_shape[2]; // Product of all dimensions after reduce_dim
    } else if (reduce_dim == 1) {
        N = input_shape[0];
        M = input_shape[2]; // Product of all dimensions after reduce_dim
    } else {
        // For simplicity, this kernel is hardcoded for reduce_dim 0 or 1.
        // For other dimensions, we fall back to PyTorch's implementation.
        return torch::sum(x, reduce_dim, true);
    }

    auto out = torch::empty({N, M}, x.options());

    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    const int num_blocks_x = M; // One block per M index
    const int num_blocks_y = N; // One block per N index

    // Allocate shared memory size for the reduction kernel
    size_t shared_mem_bytes = block_size * sizeof(float);

    hipLaunchKernelGGL(sum_reduction_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size),
                       shared_mem_bytes,
                       0, // stream 0 (default stream)
                       x.data_ptr<float>(),
                       out.data_ptr<float>(),
                       N, M, reduce_dim);

    // If reduce_dim was 0, we need to add a singleton dimension back
    if (reduce_dim == 0) {
        out = out.view({N, 1, M});
    }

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
        return self.sum_reduction.sum_reduction_hip(x, self.dim)