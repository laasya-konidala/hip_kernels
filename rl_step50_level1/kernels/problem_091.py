import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

cumsum_reverse_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void cumsum_reverse_kernel(const float* x, float* out, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Calculate the index along the specified dimension
        int dim_idx = idx % (size / dim);

        // Calculate the starting index for the current slice along the specified dimension
        int start_idx = idx - dim_idx;

        // Calculate the sum for the current element
        float sum = 0.0f;
        for (int i = 0; i < dim; ++i) {
            sum += x[start_idx + i];
        }
        out[idx] = sum;
    }
}

torch::Tensor cumsum_reverse_hip(torch::Tensor x, int dim) {
    // Ensure the input tensor is contiguous
    x = x.contiguous();

    // Get the total number of elements
    auto size = x.numel();

    // Create an output tensor with the same shape and type as the input
    auto out = torch::zeros_like(x);

    // Get the size of the dimension along which to perform the reverse cumulative sum
    auto dim_size = x.size(dim);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    cumsum_reverse_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        size,
        dim_size
    );

    return out;
}
"""

cumsum_reverse = load_inline(
    name="cumsum_reverse",
    cpp_sources=cumsum_reverse_cpp_source,
    functions=["cumsum_reverse_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """A model that performs a reverse cumulative sum operation along a specified dimension."""

    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.cumsum_reverse = cumsum_reverse

    def forward(self, x):
        # The original model performs: torch.cumsum(x.flip(self.dim), dim=self.dim).flip(self.dim)
        # Our custom kernel directly computes the reverse cumulative sum.
        return self.cumsum_reverse.cumsum_reverse_hip(x, self.dim)

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    return [torch.rand(batch_size, *input_shape)]

def get_init_inputs():
    return [dim]