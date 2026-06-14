import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_subtract_multiply_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <algorithm> // For fmaxf

__global__ void matmul_subtract_multiply_relu_kernel(
    const float* A, const float* B, float* C,
    int M, int K, int N,
    float subtract_val, float multiply_val) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[row * K + k_idx] * B[k_idx * N + col];
        }

        float val = sum - subtract_val;
        val = val * multiply_val;
        C[row * N + col] = fmaxf(0.0f, val);
    }
}

torch::Tensor matmul_subtract_multiply_relu_hip(
    torch::Tensor A, torch::Tensor B,
    float subtract_val, float multiply_val) {
    
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    matmul_subtract_multiply_relu_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
        M, K, N, subtract_val, multiply_val);

    return C;
}
"""

matmul_subtract_multiply_relu = load_inline(
    name="matmul_subtract_multiply_relu",
    cpp_sources=matmul_subtract_multiply_relu_cpp_source,
    functions=["matmul_subtract_multiply_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super(ModelNew, self).__init__()
        self.linear_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.linear_bias = nn.Parameter(torch.zeros(out_features))
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value
        self.matmul_subtract_multiply_relu = matmul_subtract_multiply_relu

    def forward(self, x):
        # Perform linear transformation: x = x @ self.linear_weight.t() + self.linear_bias
        # Then apply custom fused kernel for subtraction, multiplication, and ReLU
        return self.matmul_subtract_multiply_relu.matmul_subtract_multiply_relu_hip(
            x, self.linear_weight,
            self.subtract_value, self.multiply_value
        ) + self.linear_bias