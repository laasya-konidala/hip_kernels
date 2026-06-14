import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

frobenius_norm_normalize_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void frobenius_norm_normalize_kernel(const float* x, float* out, float norm, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] / norm;
    }
}

float calculate_frobenius_norm(const float* x, int size) {
    float sum_sq = 0.0f;
    for (int i = 0; i < size; ++i) {
        sum_sq += x[i] * x[i];
    }
    return sqrtf(sum_sq);
}

torch::Tensor frobenius_norm_normalize_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    // Calculate Frobenius norm
    float norm = calculate_frobenius_norm(x.data_ptr<float>(), size);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    frobenius_norm_normalize_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), norm, size);

    return out;
}
"""

frobenius_norm_normalize = load_inline(
    name="frobenius_norm_normalize",
    cpp_sources=frobenius_norm_normalize_cpp_source,
    functions=["frobenius_norm_normalize_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.frobenius_norm_normalize = frobenius_norm_normalize

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.frobenius_norm_normalize.frobenius_norm_normalize_hip(x)