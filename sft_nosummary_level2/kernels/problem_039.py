import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_scale_batchnorm_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

__global__ void gemm_scale_kernel(const float* input, const float* weight, const float* scale, float* output,
                                   int N, int M, int K) {
    // N: batch_size, M: out_features, K: in_features
    int n_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int m_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (n_idx < N && m_idx < M) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += input[n_idx * K + k_idx] * weight[m_idx * K + k_idx];
        }
        output[n_idx * M + m_idx] = sum * scale[m_idx];
    }
}

__global__ void batchnorm_kernel(float* input, const float* running_mean, const float* running_var,
                                 float* output, int N, int C, float eps) {
    // N: batch_size, C: out_features
    int n_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int c_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (n_idx < N && c_idx < C) {
        float x = input[n_idx * C + c_idx];
        float mean = running_mean[c_idx];
        float var = running_var[c_idx];
        
        output[n_idx * C + c_idx] = (x - mean) / sqrtf(var + eps);
    }
}

torch::Tensor gemm_scale_hip(torch::Tensor input, torch::Tensor weight, torch::Tensor scale) {
    auto N = input.size(0); // batch_size
    auto K = input.size(1); // in_features
    auto M = weight.size(0); // out_features

    auto output = torch::empty({N, M}, input.options());

    const int TILE_DIM_X = 32;
    const int TILE_DIM_Y = 32;
    dim3 grid((M + TILE_DIM_X - 1) / TILE_DIM_X, (N + TILE_DIM_Y - 1) / TILE_DIM_Y);
    dim3 block(TILE_DIM_X, TILE_DIM_Y);

    gemm_scale_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        N, M, K
    );

    return output;
}

torch::Tensor batchnorm_hip(torch::Tensor input, torch::Tensor running_mean, torch::Tensor running_var, float eps) {
    auto N = input.size(0); // batch_size
    auto C = input.size(1); // out_features

    auto output = torch::empty_like(input);

    const int TILE_DIM_X = 32;
    const int TILE_DIM_Y = 32;
    dim3 grid((C + TILE_DIM_X - 1) / TILE_DIM_X, (N + TILE_DIM_Y - 1) / TILE_DIM_Y);
    dim3 block(TILE_DIM_X, TILE_DIM_Y);

    batchnorm_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, eps
    );

    return output;
}
"""

gemm_scale_batchnorm = load_inline(
    name="gemm_scale_batchnorm",
    cpp_sources=gemm_scale_batchnorm_cpp_source,
    functions=["gemm_scale_hip", "batchnorm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.gemm_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum)
        
        # Initialize running_mean and running_var for batchnorm
        self.register_buffer('running_mean', torch.zeros(out_features))
        self.register_buffer('running_var', torch.ones(out_features))

    def forward(self, x):
        # Perform GEMM and scaling
        x = gemm_scale_batchnorm.gemm_scale_hip(x, self.gemm_weight, self.scale)
        
        # Update running_mean and running_var for batchnorm
        if self.training:
            current_mean = x.mean(dim=0)
            current_var = x.var(dim=0, unbiased=False)
            
            self.running_mean = (1 - self.bn.momentum) * self.running_mean + self.bn.momentum * current_mean
            self.running_var = (1 - self.bn.momentum) * self.running_var + self.bn.momentum * current_var
        
        # Apply batchnorm using the updated running_mean and running_var
        x = gemm_scale_batchnorm.batchnorm_hip(x, self.running_mean, self.running_var, self.bn.eps)
        
        return x