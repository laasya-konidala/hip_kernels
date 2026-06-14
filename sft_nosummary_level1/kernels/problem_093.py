import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

masked_cumsum_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <vector>

__global__ void masked_cumsum_kernel(const float* x, const bool* mask, float* out, int batch_size, int input_shape, int dim) {
    if (dim == 1) {
        // Each thread processes one row (batch element)
        int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (batch_idx < batch_size) {
            float current_sum = 0.0f;
            for (int i = 0; i < input_shape; ++i) {
                int flat_idx = batch_idx * input_shape + i;
                if (mask[flat_idx]) {
                    current_sum += x[flat_idx];
                }
                out[flat_idx] = current_sum;
            }
        }
    } else {
        // For simplicity, this kernel only supports dim=1. For other dimensions, we can add more logic.
        // This is a placeholder for potential future expansion.
        printf("Unsupported dimension for masked_cumsum_kernel\\n");
    }
}

torch::Tensor masked_cumsum_hip(torch::Tensor x, torch::Tensor mask, int dim) {
    // Basic checks for tensor properties
    TORCH_CHECK(x.is_cuda(), "Input tensor x must be on GPU");
    TORCH_CHECK(mask.is_cuda(), "Mask tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor x must be a floating-point type");
    TORCH_CHECK(mask.is_bool(), "Mask tensor must be a boolean type");
    TORCH_CHECK(x.dim() == 2, "Input tensor x must be 2D for this kernel");
    TORCH_CHECK(mask.dim() == 2, "Mask tensor must be 2D for this kernel");
    TORCH_CHECK(x.sizes() == mask.sizes(), "Input tensor x and mask must have the same shape");

    auto batch_size = x.size(0);
    auto input_shape = x.size(1);

    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    masked_cumsum_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        mask.data_ptr<bool>(),
        out.data_ptr<float>(),
        batch_size,
        input_shape,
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
        super(ModelNew, self).__init__()
        self.dim = dim
        self.masked_cumsum = masked_cumsum

    def forward(self, x, mask):
        return self.masked_cumsum.masked_cumsum_hip(x, mask, self.dim)