import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

l1_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fabsf

__global__ void l1_norm_kernel(const float* x, float* out, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float sum_abs = 0.0f;
        for (int j = 0; j < dim; ++j) {
            sum_abs += fabsf(x[idx * dim + j]);
        }
        out[idx] = sum_abs;
    }
}

torch::Tensor l1_norm_hip(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto batch_size = x.size(0);
    auto dim = x.size(1);
    auto out_mean = torch::empty({batch_size}, x.options());

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    l1_norm_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out_mean.data_ptr<float>(), batch_size, dim);

    // Calculate mean by dividing by dim
    hipLaunchKernelGGL(divide_by_scalar_kernel, dim3(num_blocks), dim3(block_size), 0, 0,
                       out_mean.data_ptr<float>(), out_mean.data_ptr<float>(), dim);

    return out_mean.view({batch_size, 1});
}

__global__ void divide_by_scalar_kernel(float* in_out, float scalar, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        in_out[idx] /= scalar;
    }
}
"""

l1_norm = load_inline(
    name="l1_norm",
    cpp_sources=l1_norm_cpp_source,
    functions=["l1_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.l1_norm = l1_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x / self.l1_norm.l1_norm_hip(x)