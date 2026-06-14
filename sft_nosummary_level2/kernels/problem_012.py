import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_multiply_leakyrelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void gemm_multiply_leakyrelu_kernel(
    const float* A, const float* B, const float* C, float* D,
    int M, int N, int K, float multiplier, float negative_slope) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[row * K + k_idx] * B[k_idx * N + col];
        }
        
        float val = (sum + C[row * N + col]) * multiplier;
        D[row * N + col] = (val > 0.0f) ? val : val * negative_slope;
    }
}

torch::Tensor gemm_multiply_leakyrelu_hip(
    torch::Tensor A, torch::Tensor B, torch::Tensor C, float multiplier, float negative_slope) {
    
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto D = torch::empty({M, N}, A.options());

    const int TILE_DIM_X = 32;
    const int TILE_DIM_Y = 32;
    dim3 threads(TILE_DIM_X, TILE_DIM_Y);
    dim3 blocks((N + TILE_DIM_X - 1) / TILE_DIM_X, (M + TILE_DIM_Y - 1) / TILE_DIM_Y);

    gemm_multiply_leakyrelu_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), D.data_ptr<float>(),
        M, N, K, multiplier, negative_slope);

    return D;
}
"""

gemm_multiply_leakyrelu = load_inline(
    name="gemm_multiply_leakyrelu",
    cpp_sources=gemm_multiply_leakyrelu_cpp_source,
    functions=["gemm_multiply_leakyrelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.multiplier = multiplier
        self.negative_slope = negative_slope
        self.gemm.weight.data = self.gemm.weight.data.contiguous() # Ensure weight is contiguous for kernel
        self.gemm.bias.data = self.gemm.bias.data.contiguous()     # Ensure bias is contiguous for kernel

        # Store the loaded inline extension for use in forward pass
        self.gemm_multiply_leakyrelu_op = gemm_multiply_leakyrelu

    def forward(self, x):
        # Call the fused HIP kernel for GEMM, multiplication, and LeakyReLU
        return self.gemm_multiply_leakyrelu_op.gemm_multiply_leakyrelu_hip(
            self.gemm.weight, self.gemm.bias, x, self.multiplier, self.negative_slope
        )