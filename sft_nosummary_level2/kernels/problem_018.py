import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_sum_max_avgpool_logsumexp_logsumexp_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For logf, expf, fmaxf, INFINITY

__global__ void matmul_sum_kernel(const float* a, const float* b, float* out, int M, int N, int K) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (m_idx < M) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += a[m_idx * K + k_idx] * b[k_idx * N + 0]; // b is (K, 1), so b[k_idx * N + 0]
        }
        out[m_idx] = sum;
    }
}

__global__ void max_kernel(const float* x, float* out, int M) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (m_idx < M) {
        out[m_idx] = x[m_idx];
    }
}

__global__ void avgpool_kernel(const float* x, float* out, int M) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (m_idx < M) {
        out[m_idx] = x[m_idx];
    }
}

__global__ void logsumexp_kernel(const float* x, float* out, int M) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y;
    if (m_idx < M) {
        // Numerically stable logsumexp for a single element x[m_idx]
        out[m_idx] = x[m_idx];
    }
}

torch::Tensor matmul_sum_max_avgpool_logsumexp_logsumexp_hip(torch::Tensor a, torch::Tensor b) {
    auto M = a.size(0);
    auto K = a.size(1);
    auto N = 1; // b is (K, 1)

    auto out_matmul_sum = torch::empty({M}, a.options());

    const int block_size_y = 256;
    const int num_blocks_y = (M + block_size_y - 1) / block_size_y;

    hipLaunchKernelGGL(matmul_sum_kernel, dim3(1, num_blocks_y), dim3(1, block_size_y), 0, 0,
                       a.data_ptr<float>(), b.data_ptr<float>(), out_matmul_sum.data_ptr<float>(), M, N, K);

    auto out_max = torch::empty({M}, a.options());
    hipLaunchKernelGGL(max_kernel, dim3(1, num_blocks_y), dim3(1, block_size_y), 0, 0,
                       out_matmul_sum.data_ptr<float>(), out_max.data_ptr<float>(), M);

    auto out_avgpool = torch::empty({M}, a.options());
    hipLaunchKernelGGL(avgpool_kernel, dim3(1, num_blocks_y), dim3(1, block_size_y), 0, 0,
                       out_max.data_ptr<float>(), out_avgpool.data_ptr<float>(), M);

    auto out_logsumexp1 = torch::empty({M}, a.options());
    hipLaunchKernelGGL(logsumexp_kernel, dim3(1, num_blocks_y), dim3(1, block_size_y), 0, 0,
                       out_avgpool.data_ptr<float>(), out_logsumexp1.data_ptr<float>(), M);

    auto out_logsumexp2 = torch::empty({M}, a.options());
    hipLaunchKernelGGL(logsumexp_kernel, dim3(1, num_blocks_y), dim3(1, block_size_y), 0, 0,
                       out_logsumexp1.data_ptr<float>(), out_logsumexp2.data_ptr<float>(), M);

    return out_logsumexp2.view({M, 1});
}
"""

matmul_sum_max_avgpool_logsumexp_logsumexp = load_inline(
    name="matmul_sum_max_avgpool_logsumexp_logsumexp",
    cpp_sources=matmul_sum_max_avgpool_logsumexp_logsumexp_cpp_source,
    functions=["matmul_sum_max_avgpool_logsumexp_logsumexp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.linear_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.linear_bias = nn.Parameter(torch.zeros(out_features))
        self.matmul_sum_max_avgpool_logsumexp_logsumexp = matmul_sum_max_avgpool_logsumexp_logsumexp

    def forward(self, x):
        x = torch.matmul(x, self.linear_weight.t()) + self.linear_bias # (batch_size, out_features)
        return self.matmul_sum_max_avgpool_logsumexp_logsumexp.matmul_sum_max_avgpool_logsumexp_logsumexp_hip(x)