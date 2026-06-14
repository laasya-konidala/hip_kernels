import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

masked_cumsum_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* out, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Calculate the index along the specified dimension
        int dim_idx = idx % (size / dim);

        // Initialize the cumulative sum for this element
        float current_sum = 0.0f;

        // Iterate over the elements along the specified dimension
        for (int i = 0; i <= dim_idx; ++i) {
            // Calculate the linear index for the current element
            int current_linear_idx = idx - dim_idx + i;

            // Add the element to the cumulative sum if the mask is True
            if (mask[current_linear_idx]) {
                current_sum += x[current_linear_idx];
            }
        }
        out[idx] = current_sum;
    }
}

torch::Tensor masked_cumsum_hip(torch::Tensor x, torch::Tensor mask, int dim) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    mask = mask.contiguous();

    // Get the total number of elements
    auto size = x.numel();

    // Create an output tensor with the same shape and type as the input
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    masked_cumsum_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        mask.data_ptr<bool>(),
        out.data_ptr<float>(),
        size,
        dim
    );

    return out;
}
"""

masked_cumsum = load_inline(
    name="masked_cumsum",
    cpp_sources=masked_cumsum_cpp_source,
    functions=["masked_cumsum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.masked_cumsum = masked_cumsum

    def forward(self, x, mask):
        return self.masked_cumsum.masked_cumsum_hip(x, mask, self.dim)