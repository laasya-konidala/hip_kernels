import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

max_reduction_cpp_source = """
#include <hip/hip_runtime.h>
#include <limits> // For std::numeric_limits

__global__ void max_reduction_kernel(const float* x, float* out, int N, int M, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float current_max = std::numeric_limits<float>::lowest();
        for (int j = 0; j < M; ++j) {
            int input_idx;
            if (dim == 0) {
                input_idx = j * N + idx;
            } else if (dim == 1) {
                input_idx = idx * M + j;
            } else {
                return; // This kernel is only optimized for reduction over dimensions 0 and 1.
            }
            current_max = fmaxf(current_max, x[input_idx]);
        }
        out[idx] = current_max;
    }
}

torch::Tensor max_reduction_hip(torch::Tensor x, int dim) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto shape = x.sizes();
    int N, M;
    if (dim == 0) {
        N = shape[1];
        M = shape[0];
    } else if (dim == 1) {
        N = shape[0];
        M = shape[1];
    } else {
        TORCH_CHECK(false, "This kernel only supports reduction over dimensions 0 and 1.");
    }

    auto out = torch::empty({N}, x.options());

    const int block_size = 256;
    const int num_blocks = (N + block_size - 1) / block_size;

    max_reduction_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, M, dim);

    return out;
}
"""

max_reduction = load_inline(
    name="max_reduction",
    cpp_sources=max_reduction_cpp_source,
    functions=["max_reduction_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.max_reduction = max_reduction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_reduction.max_reduction_hip(x, self.dim)