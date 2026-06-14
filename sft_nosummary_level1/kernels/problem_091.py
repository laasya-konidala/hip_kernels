import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

cumsum_reverse_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void cumsum_reverse_kernel(const float* x, float* out, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int current_idx = idx % dim;
        int batch_idx = idx / dim;
        float sum_val = 0.0f;
        for (int i = current_idx; i < size / dim; i += dim) {
            sum_val += x[batch_idx * dim + i];
        }
        out[idx] = sum_val;
    }
}

torch::Tensor cumsum_reverse_hip(torch::Tensor x, int dim) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    cumsum_reverse_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size, dim);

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
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.cumsum_reverse = cumsum_reverse

    def forward(self, x):
        # The original forward pass was:
        # return torch.cumsum(x.flip(self.dim), dim=self.dim).flip(self.dim)
        # This is equivalent to a reverse cumulative sum along the specified dimension.
        # We replace it with our custom HIP kernel.
        return self.cumsum_reverse.cumsum_reverse_hip(x, self.dim)