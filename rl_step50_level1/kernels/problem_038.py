import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

l1_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fabsf

__global__ void l1_norm_kernel(const float* x, float* out, int batch_size, int dim) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        float abs_sum = 0.0f;
        // Calculate the sum of absolute values for the current batch item
        for (int i = 0; i < dim; ++i) {
            abs_sum += fabsf(x[batch_idx * dim + i]);
        }
        float mean_abs = abs_sum / dim;
        
        // Divide each element of the current batch item by the mean absolute value
        for (int i = 0; i < dim; ++i) {
            out[batch_idx * dim + i] = x[batch_idx * dim + i] / mean_abs;
        }
    }
}

torch::Tensor l1_norm_hip(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be of float32 type");
    TORCH_CHECK(x.dim() == 2, "Input tensor must be 2-dimensional (batch_size, dim)");

    int batch_size = x.size(0);
    int dim = x.size(1);

    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = batch_size;

    l1_norm_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        dim
    );

    return out;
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
        return self.l1_norm.l1_norm_hip(x)

batch_size = 32768
# choose dim so total <2^31
dim = 65535

def get_inputs():
    x = torch.rand(batch_size, dim).cuda() # Ensure input is on GPU
    return [x]

def get_init_inputs():
    return []