import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

cumsum_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <vector>

__global__ void cumsum_kernel(const float* x_ptr, float* out_ptr, int size, int dim_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int current_dim_idx = idx % dim_size;
        if (current_dim_idx == 0) {
            out_ptr[idx] = x_ptr[idx];
        } else {
            out_ptr[idx] = out_ptr[idx - 1] + x_ptr[idx];
        }
    }
}

torch::Tensor cumsum_hip(torch::Tensor x, int dim) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be of float32 type");

    auto input_shape = x.sizes();
    int total_elements = x.numel();
    int dim_size = input_shape[dim];

    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    cumsum_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        total_elements,
        dim_size
    );

    return out;
}
"""

cumsum = load_inline(
    name="cumsum",
    cpp_sources=cumsum_cpp_source,
    functions=["cumsum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a cumulative sum (prefix sum) operation along a specified dimension
    using a custom HIP kernel.
    """

    def __init__(self, dim):
        """
        Initialize the ModelNew with the dimension for the cumulative sum operation.

        Args:
            dim (int): The dimension along which to perform the cumulative sum.
        """
        super(ModelNew, self).__init__()
        self.dim = dim
        self.cumsum_op = cumsum

    def forward(self, x):
        """
        Forward pass for the ModelNew, computing the cumulative sum along the specified dimension
        using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, *input_shape), where `*input_shape` 
                              can vary depending on the use case.

        Returns:
            torch.Tensor: Tensor of the same shape as `x` after applying cumulative sum along `dim`.
        """
        return self.cumsum_op.cumsum_hip(x, self.dim)