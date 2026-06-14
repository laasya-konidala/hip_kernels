import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_divide_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff

__global__ void matmul_divide_gelu_kernel(const float* a, const float* b, float* out, int M, int N, int K, float divisor) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += a[row * K + k] * b[k * N + col];
        }
        sum /= divisor;

        // GELU activation: x = 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        float gelu_val = 0.5f * sum * (1.0f + erff(sum * INV_SQRT2_F));
        out[row * N + col] = gelu_val;
    }
}

torch::Tensor matmul_divide_gelu_hip(torch::Tensor a, torch::Tensor b, float divisor) {
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);

    auto out = torch::empty({M, N}, a.options());

    const int TILE_DIM_X = 32;
    const int TILE_DIM_Y = 32;
    dim3 threads(TILE_DIM_X, TILE_DIM_Y);
    dim3 blocks((N + TILE_DIM_X - 1) / TILE_DIM_X, (M + TILE_DIM_Y - 1) / TILE_DIM_Y);

    matmul_divide_gelu_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), M, N, K, divisor);

    return out;
}
"""

matmul_divide_gelu = load_inline(
    name="matmul_divide_gelu",
    cpp_sources=matmul_divide_gelu_cpp_source,
    functions=["matmul_divide_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, output_size, divisor) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(output_size, input_size))
        self.bias = nn.Parameter(torch.randn(output_size))
        self.divisor = divisor
        self.matmul_divide_gelu = matmul_divide_gelu

    def forward(self, x):
        # Perform the linear transformation: x = x @ self.weight.T + self.bias
        # Then divide by self.divisor and apply GELU activation.
        # The custom kernel fuses matmul, division, and GELU.
        return self.matmul_divide_gelu.matmul_divide_gelu_hip(x, self.weight, self.divisor)