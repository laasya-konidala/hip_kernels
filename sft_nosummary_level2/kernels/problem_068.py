import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_min_subtract_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void matmul_min_subtract_kernel(const float* A, const float* B, float* C, float constant, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[row * K + k_idx] * B[k_idx * N + col];
        }

        // Apply min(sum, constant)
        sum = (sum < constant) ? sum : constant;

        // Subtract constant
        C[row * N + col] = sum - constant;
    }
}

torch::Tensor matmul_min_subtract_hip(torch::Tensor A, torch::Tensor B, float constant) {
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const int TILE_DIM_X = 32;
    const int TILE_DIM_Y = 32;
    dim3 threads(TILE_DIM_X, TILE_DIM_Y);
    dim3 blocks((N + TILE_DIM_X - 1) / TILE_DIM_X, (M + TILE_DIM_Y - 1) / TILE_DIM_Y);

    matmul_min_subtract_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        constant,
        M, K, N
    );

    return C;
}
"""

matmul_min_subtract = load_inline(
    name="matmul_min_subtract",
    cpp_sources=matmul_min_subtract_cpp_source,
    functions=["matmul_min_subtract_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super(ModelNew, self).__init__()
        self.linear_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.constant = nn.Parameter(torch.tensor(constant))
        self.matmul_min_subtract = matmul_min_subtract

    def forward(self, x):
        # Perform the linear transformation (matmul) manually
        # x is (batch_size, in_features)
        # self.linear_weight is (out_features, in_features)
        # Output will be (batch_size, out_features)
        
        # Ensure input is on the correct device
        if not x.is_cuda:
            x = x.cuda()
        if not self.linear_weight.is_cuda:
            self.linear_weight = self.linear_weight.cuda()

        # Call the fused HIP kernel for matmul, min, and subtract
        return self.matmul_min_subtract.matmul_min_subtract_hip(x, self.linear_weight.t(), self.constant.item())