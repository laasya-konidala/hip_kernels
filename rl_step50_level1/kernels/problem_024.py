import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

log_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, fmaxf

__global__ void log_softmax_kernel(const float* x, float* out, int batch_size, int dim) {
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        // Calculate the maximum value for numerical stability
        float max_val = -INFINITY;
        for (int i = 0; i < dim; ++i) {
            max_val = fmaxf(max_val, x[batch_idx * dim + i]);
        }

        // Compute the sum of exponentials (denominator)
        float sum_exp = 0.0f;
        for (int i = 0; i < dim; ++i) {
            sum_exp += expf(x[batch_idx * dim + i] - max_val);
        }

        // Compute log_softmax for each element
        for (int i = 0; i < dim; ++i) {
            out[batch_idx * dim + i] = x[batch_idx * dim + i] - max_val - logf(sum_exp);
        }
    }
}

torch::Tensor log_softmax_hip(torch::Tensor x, int dim) {
    // Ensure the input tensor is on the CUDA device
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get dimensions
    auto batch_size = x.size(0);
    auto dim_size = x.size(1);

    // Create output tensor
    auto out = torch::zeros_like(x);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = batch_size;

    // Launch the HIP kernel
    log_softmax_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        dim_size
    );

    return out;
}
"""

log_softmax = load_inline(
    name="log_softmax",
    cpp_sources=log_softmax_cpp_source,
    functions=["log_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim
        self.log_softmax = log_softmax

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.log_softmax.log_softmax_hip(x, self.dim)