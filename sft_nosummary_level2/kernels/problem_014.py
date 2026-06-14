import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_divide_sum_scaling_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void gemm_divide_sum_scaling_kernel(
    const float* x, const float* weight, float* out,
    int batch_size, int input_size, int hidden_size, float scaling_factor) {
    
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        float sum = 0.0f;
        for (int i = 0; i < input_size; ++i) {
            for (int j = 0; j < hidden_size; ++j) {
                sum += x[batch_idx * input_size + i] * weight[j * input_size + i];
            }
        }
        sum /= 2.0f;
        out[batch_idx] = sum * scaling_factor;
    }
}

torch::Tensor gemm_divide_sum_scaling_hip(
    torch::Tensor x, torch::Tensor weight, float scaling_factor) {
    
    auto batch_size = x.size(0);
    auto input_size = x.size(1);
    auto hidden_size = weight.size(0);

    auto out = torch::empty({batch_size, 1}, x.options());

    const int num_blocks = batch_size;
    const int block_size = 1;

    gemm_divide_sum_scaling_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), weight.data_ptr<float>(), out.data_ptr<float>(),
        batch_size, input_size, hidden_size, scaling_factor);

    return out;
}
"""

gemm_divide_sum_scaling = load_inline(
    name="gemm_divide_sum_scaling",
    cpp_sources=gemm_divide_sum_scaling_cpp_source,
    functions=["gemm_divide_sum_scaling_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor
        self.gemm_divide_sum_scaling = gemm_divide_sum_scaling

    def forward(self, x):
        return self.gemm_divide_sum_scaling.gemm_divide_sum_scaling_hip(x, self.weight, self.scaling_factor)