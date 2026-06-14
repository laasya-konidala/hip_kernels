import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_sigmoid_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void matmul_sigmoid_sum_kernel(const float* a, const float* b, float* out, int M, int N, int K) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (m_idx < M) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            float val = 0.0f;
            for (int n_idx = 0; n_idx < N; ++n_idx) {
                val += a[m_idx * N + n_idx] * b[n_idx * K + k_idx];
            }
            sum += 1.0f / (1.0f + expf(-val)); // Sigmoid activation
        }
        out[m_idx] = sum;
    }
}

torch::Tensor matmul_sigmoid_sum_hip(torch::Tensor a, torch::Tensor b) {
    auto M = a.size(0);
    auto N = a.size(1);
    auto K = b.size(1);

    auto out = torch::empty({M, 1}, a.options());

    const int block_size_x = 32;
    const int block_size_y = 32;
    const dim3 block_dim(block_size_x, block_size_y);
    const dim3 grid_dim(1, (M + block_size_y - 1) / block_size_y);

    matmul_sigmoid_sum_kernel<<<grid_dim, block_dim>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), M, N, K);

    return out;
}
"""

matmul_sigmoid_sum = load_inline(
    name="matmul_sigmoid_sum",
    cpp_sources=matmul_sigmoid_sum_cpp_source,
    functions=["matmul_sigmoid_sum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size) -> None:
        super().__init__()
        self.linear_weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.matmul_sigmoid_sum = matmul_sigmoid_sum

    def forward(self, x):
        x = torch.mm(x, self.linear_weight.t()) # Perform matmul manually
        return self.matmul_sigmoid_sum.matmul_sigmoid_sum_hip(x, torch.ones(1, hidden_size)).squeeze(1)