import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

exclusive_cumsum_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void exclusive_cumsum_kernel(const float* x, float* out, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (dim == 0) {
            if (idx == 0) {
                out[idx] = 0.0f;
            } else {
                out[idx] = x[idx - 1];
            }
        } else if (dim == 1) {
            int row = idx / size;
            int col = idx % size;
            if (col == 0) {
                out[row * size + col] = 0.0f;
            } else {
                out[row * size + col] = x[row * size + col - 1];
            }
        }
    }
}

torch::Tensor exclusive_cumsum_hip(torch::Tensor x, int dim) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    exclusive_cumsum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size, dim);

    return out;
}
"""

exclusive_cumsum = load_inline(
    name="exclusive_cumsum",
    cpp_sources=exclusive_cumsum_cpp_source,
    functions=["exclusive_cumsum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.exclusive_cumsum = exclusive_cumsum

    def forward(self, x):
        if self.dim < 0:
            self.dim += x.dim()

        if self.dim == x.dim() - 1:
            cumsum_input = x.narrow(self.dim, 0, x.size(self.dim) - 1)
            cumsum_result = self.exclusive_cumsum.exclusive_cumsum_hip(cumsum_input, self.dim)
            zero_pad = torch.zeros_like(x.select(self.dim, 0).unsqueeze(self.dim))
            return torch.cat((zero_pad, cumsum_result), dim=self.dim)
        else:
            # For dimensions other than the last, we need to handle the case where the dimension is not contiguous.
            # This is a more complex scenario and might require a different approach or a more sophisticated kernel.
            # For simplicity, we fall back to the original PyTorch implementation for non-last dimensions.
            cumsum = torch.cumsum(x.narrow(dim=self.dim, start=0, length=x.size(self.dim) - 1), dim=self.dim)
            return torch.cat((torch.zeros_like(x.select(self.dim, 0).unsqueeze(self.dim)), cumsum), dim=self.dim)