import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

argmin_cpp_source = """
#include <hip/hip_runtime.h>
#include <limits> // For std::numeric_limits

__global__ void argmin_kernel(const float* x, int* out, int N, int M, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float min_val = std::numeric_limits<float>::max();
        int min_idx = -1;

        if (dim == 0) {
            for (int i = 0; i < M; ++i) {
                float val = x[i * N + idx];
                if (val < min_val) {
                    min_val = val;
                    min_idx = i;
                }
            }
        } else if (dim == 1) {
            for (int i = 0; i < M; ++i) {
                float val = x[idx * M + i];
                if (val < min_val) {
                    min_val = val;
                    min_idx = i;
                }
            }
        }

        out[idx] = min_idx;
    }
}

torch::Tensor argmin_hip(torch::Tensor x, int dim) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto shape = x.sizes();
    int N, M;

    if (dim == 0) {
        N = shape[0];
        M = shape[1];
    } else if (dim == 1) {
        N = shape[0];
        M = shape[1];
    } else {
        TORCH_CHECK(false, "Unsupported dimension for argmin");
    }

    auto out = torch::empty({N}, x.options().dtype(torch::kInt));

    const int block_size = 256;
    const int num_blocks = (N + block_size - 1) / block_size;

    argmin_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<int>(), N, M, dim);

    return out;
}
"""

argmin = load_inline(
    name="argmin",
    cpp_sources=argmin_cpp_source,
    functions=["argmin_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.argmin_op = argmin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.argmin_op.argmin_hip(x, self.dim)