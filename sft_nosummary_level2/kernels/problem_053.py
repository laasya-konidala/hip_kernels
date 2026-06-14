import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_scaling_hardtanh_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, fmaxf, fminf

// GELU approximation using erf
__device__ float gelu_approx(float x) {
    // GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

__global__ void gemm_scaling_hardtanh_gelu_kernel(
    const float* a, int M, int K,
    const float* b, int K, int N,
    float* out, int M, int N,
    float scaling_factor,
    float hardtanh_min,
    float hardtanh_max) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += a[row * K + k_idx] * b[k_idx * N + col];
        }

        // Apply scaling
        sum *= scaling_factor;

        // Apply Hardtanh: max(min_val, min(max_val, x))
        sum = fmaxf(hardtanh_min, fminf(hardtanh_max, sum));

        // Apply GELU approximation
        out[row * N + col] = gelu_approx(sum);
    }
}

torch::Tensor gemm_scaling_hardtanh_gelu_hip(
    torch::Tensor a, torch::Tensor b, float scaling_factor, float hardtanh_min, float hardtanh_max) {
    
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);

    auto out = torch::empty({M, N}, a.options());

    const int TILE_DIM_X = 32;
    const int TILE_DIM_Y = 32;
    dim3 threads(TILE_DIM_X, TILE_DIM_Y);
    dim3 blocks((N + TILE_DIM_X - 1) / TILE_DIM_X, (M + TILE_DIM_Y - 1) / TILE_DIM_Y);

    gemm_scaling_hardtanh_gelu_kernel<<<blocks, threads>>>(
        a.data_ptr<float>(), M, K,
        b.data_ptr<float>(), K, N,
        out.data_ptr<float>(), M, N,
        scaling_factor,
        hardtanh_min,
        hardtanh_max
    );

    return out;
}
"""

gemm_scaling_hardtanh_gelu = load_inline(
    name="gemm_scaling_hardtanh_gelu",
    cpp_sources=gemm_scaling_hardtanh_gelu_cpp_source,
    functions=["gemm_scaling_hardtanh_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))
        self.scaling_factor = scaling_factor
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max
        self.gemm_scaling_hardtanh_gelu = gemm_scaling_hardtanh_gelu

    def forward(self, x):
        # Perform GEMM (x @ self.weight.t()) + bias
        x = torch.addmm(self.bias, x, self.weight.t())

        # Call the fused HIP kernel for scaling, hardtanh, and GELU
        return self.gemm_scaling_hardtanh_gelu.gemm_scaling_hardtanh_gelu_hip(x, self.weight.t(), self.scaling_factor, self.hardtanh_min, self.hardtanh_max)