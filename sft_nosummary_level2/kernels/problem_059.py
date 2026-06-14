import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_swish_scaling_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void matmul_swish_scaling_kernel(const float* A, const float* B, float* C, int M, int K, int N, float scaling_factor) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[row * K + k_idx] * B[k_idx * N + col];
        }

        // Swish activation: x * sigmoid(x)
        // sigmoid(x) = 1 / (1 + exp(-x))
        float sigmoid_val = 1.0f / (1.0f + expf(-sum));
        sum *= sigmoid_val;

        sum *= scaling_factor;
        C[row * N + col] = sum;
    }
}

torch::Tensor matmul_swish_scaling_hip(torch::Tensor A, torch::Tensor B, float scaling_factor) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    matmul_swish_scaling_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N,
        scaling_factor
    );

    return C;
}
"""

matmul_swish_scaling = load_inline(
    name="matmul_swish_scaling",
    cpp_sources=matmul_swish_scaling_cpp_source,
    functions=["matmul_swish_scaling_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.scaling_factor = scaling_factor
        self.weight = nn.Parameter(torch.randn(out_features, in_features)) # nn.Linear's weight is (out_features, in_features)
        
        # Load the custom HIP kernel
        self.matmul_swish_scaling = matmul_swish_scaling

    def forward(self, x):
        # Ensure input tensor is on the correct device
        if not x.is_cuda:
            x = x.cuda()

        # Perform the fused operation using the custom HIP kernel
        # The kernel expects (M, K) @ (K, N) which translates to (batch_size, in_features) @ (out_features, in_features)
        # So A is x, B is self.weight.t() (PyTorch stores Linear weights as (out_features, in_features))
        return self.matmul_swish_scaling.matmul_swish_scaling_hip(x, self.weight.t(), self.scaling_factor)