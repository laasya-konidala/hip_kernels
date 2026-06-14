import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_scaling_residual_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void matmul_scaling_residual_add_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    float scaling_factor,
    int batch_size,
    int in_features,
    int out_features) {
    
    int n_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int m_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (n_idx < batch_size && m_idx < out_features) {
        float sum = 0.0f;
        for (int k = 0; k < in_features; ++k) {
            sum += input[n_idx * in_features + k] * weight[m_idx * in_features + k];
        }
        
        if (bias != nullptr) {
            sum += bias[m_idx];
        }

        float scaled_sum = sum * scaling_factor;
        output[n_idx * out_features + m_idx] = scaled_sum + sum;
    }
}

torch::Tensor matmul_scaling_residual_add_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    float scaling_factor) {

    auto batch_size = input.size(0);
    auto in_features = input.size(1);
    auto out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((out_features + TILE_DIM - 1) / TILE_DIM, (batch_size + TILE_DIM - 1) / TILE_DIM);

    hipLaunchKernelGGL(matmul_scaling_residual_add_kernel,
                       blocks,
                       threads,
                       0,
                       0,
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       bias.defined() ? bias.data_ptr<float>() : nullptr,
                       output.data_ptr<float>(),
                       scaling_factor,
                       batch_size,
                       in_features,
                       out_features);

    return output;
}
"""

matmul_scaling_residual_add = load_inline(
    name="matmul_scaling_residual_add",
    cpp_sources=matmul_scaling_residual_add_cpp_source,
    functions=["matmul_scaling_residual_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
        self.scaling_factor = scaling_factor
        self.matmul_scaling_residual_add = matmul_scaling_residual_add

    def forward(self, x):
        return self.matmul_scaling_residual_add.matmul_scaling_residual_add_hip(x, self.weight, self.bias, self.scaling_factor)