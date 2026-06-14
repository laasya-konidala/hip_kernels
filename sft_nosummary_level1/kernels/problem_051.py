import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

argmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <limits>
#include <torch/extension.h>

__global__ void argmax_kernel(const float* x, int* out, int N, int M, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int max_val_idx = -1;
        float max_val = std::numeric_limits<float>::lowest();

        for (int j = 0; j < M; ++j) {
            int current_idx = dim == 1 ? idx * M + j : j * N + idx;
            if (x[current_idx] > max_val) {
                max_val = x[current_idx];
                max_val_idx = j;
            }
        }
        out[idx] = max_val_idx;
    }
}

torch::Tensor argmax_hip(torch::Tensor x, int dim) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto shape = x.sizes().vec();
    int N = shape[0];
    int M = shape[1];

    auto out_shape = shape;
    out_shape.erase(out_shape.begin() + dim);

    auto out = torch::empty(out_shape, x.options().dtype(torch::kInt64));

    const int block_size = 256;
    const int num_blocks = N;

    argmax_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<int>(),
        N,
        M,
        dim
    );

    return out;
}
"""

argmax = load_inline(
    name="argmax",
    cpp_sources=argmax_cpp_source,
    functions=["argmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.argmax_op = argmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.argmax_op.argmax_hip(x, self.dim)