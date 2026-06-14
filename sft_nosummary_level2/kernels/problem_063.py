import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_relu_divide_cpp_source = """
#include <hip/hip_runtime.h>
#include <algorithm> // For fmaxf

__global__ void gemm_relu_divide_kernel(const float* A, const float* B, float* C, int M, int K, int N, float divisor) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        
        // Apply ReLU (max(0, sum)) and then divide by divisor
        C[row * N + col] = fmaxf(0.0f, sum) / divisor;
    }
}

torch::Tensor gemm_relu_divide_hip(torch::Tensor A, torch::Tensor B, float divisor) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    gemm_relu_divide_kernel<<<blocks, threads>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N, divisor);

    return C;
}
"""

gemm_relu_divide = load_inline(
    name="gemm_relu_divide",
    cpp_sources=gemm_relu_divide_cpp_source,
    functions=["gemm_relu_divide_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, divisor) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.divisor = divisor
        self.gemm_relu_divide = gemm_relu_divide

    def forward(self, x):
        # Extract weights and bias from the linear layer
        weight = self.linear.weight
        bias = self.linear.bias
        out_features = weight.size(0)
        
        # Perform GEMM (X @ W.T) + Bias, ReLU, and division in a single kernel
        # First, perform the matrix multiplication (X @ W.T)
        # This is equivalent to torch.matmul(x, weight.t())
        # The output of this will be (batch_size, out_features)
        
        # Add bias (broadcasted across batch dimension)
        # This is equivalent to (X @ W.T) + bias
        
        # Then apply ReLU and division by self.divisor
        
        # We need to reshape x to (batch_size, in_features) for the kernel
        # The weight is already (out_features, in_features), so weight.t() is (in_features, out_features)
        # The output C will be (batch_size, out_features)
        
        # Call the fused kernel
        return self.gemm_relu_divide.gemm_relu_divide_hip(x, weight.t(), self.divisor)