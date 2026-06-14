import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

l2_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void l2_norm_kernel(const float* x, float* out, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float sum_sq = 0.0f;
        const float* row_start = x + idx * dim;
        for (int j = 0; j < dim; ++j) {
            float val = row_start[j];
            sum_sq += val * val;
        }
        out[idx] = 1.0f / sqrtf(sum_sq);
    }
}

torch::Tensor l2_norm_hip(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto batch_size = x.size(0);
    auto dim = x.size(1);
    auto out = torch::empty({batch_size}, x.options());

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    l2_norm_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), batch_size, dim);

    return out;
}
"""

l2_norm = load_inline(
    name="l2_norm",
    cpp_sources=l2_norm_cpp_source,
    functions=["l2_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l2_norm = l2_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_factors = self.l2_norm.l2_norm_hip(x)
        return x * norm_factors.unsqueeze(-1)