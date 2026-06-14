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

__global__ void gemm_scale_kernel(const float* input, const float* weight, const float* bias, const float* scale, float* output,
                                   int N, int M, int K) {
    int n_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int k_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (n_idx < N && k_idx < K) {
        float sum = 0.0f;
        for (int m_idx = 0; m_idx < M; ++m_idx) {
            sum += input[n_idx * M + m_idx] * weight[m_idx * K + k_idx];
        }

        sum += bias[k_idx];
        sum *= scale[k_idx];
        output[n_idx * K + k_idx] = sum;
    }
}

__global__ void batchnorm_kernel(float* input, float* running_mean, float* running_var, float* save_mean, float* save_var,
                                 float eps, int N, int D) {
    int d_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (d_idx < D) {
        // Calculate mean for the current dimension
        float thread_partial_mean = 0.0f;
        for (int n_idx = 0; n_idx < N; ++n_idx) {
            thread_partial_mean += input[n_idx * D + d_idx];
        }
        float block_partial_mean;
        hipSharedMemGet(&block_partial_mean, sizeof(float));
        thread_partial_mean /= N;

        // Use shared memory for reduction
        block_partial_mean = thread_partial_mean;
        __syncthreads();

        float total_mean = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            total_mean += __shfl_sync(0xffffffff, block_partial_mean, i, blockDim.x);
        }
        total_mean /= blockDim.x;

        // Store mean for the current dimension
        running_mean[d_idx] = total_mean;
        save_mean[d_idx] = total_mean;

        // Calculate variance for the current dimension
        float thread_partial_var = 0.0f;
        for (int n_idx = 0; n_idx < N; ++n_idx) {
            float val = input[n_idx * D + d_idx] - total_mean;
            thread_partial_var += val * val;
        }
        float block_partial_var;
        hipSharedMemGet(&block_partial_var, sizeof(float));
        thread_partial_var /= N;

        // Use shared memory for reduction
        block_partial_var = thread_partial_var;
        __syncthreads();

        float total_var = 0.0f;
        for (int i = 0; i < blockDim.x; ++i) {
            total_var += __shfl_sync(0xffffffff, block_partial_var, i, blockDim.x);
        }
        total_var /= blockDim.x;

        // Store variance for the current dimension
        running_var[d_idx] = total_var;
        save_var[d_idx] = total_var;

        // Normalize the input
        float inv_std = 1.0f / sqrtf(total_var + eps);
        for (int n_idx = 0; n_idx < N; ++n_idx) {
            input[n_idx * D + d_idx] = (input[n_idx * D + d_idx] - total_mean) * inv_std;
        }
    }
}

torch::Tensor gemm_scale_hip(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor scale) {
    auto N = input.size(0);
    auto M = input.size(1);
    auto K = weight.size(1);

    auto output = torch::empty({N, K}, input.options());

    const int block_x = 32; // Threads per block in X dimension
    const int block_y = 32; // Threads per block in Y dimension
    const dim3 threads(block_x, block_y);
    const dim3 blocks((K + block_x - 1) / block_x, (N + block_y - 1) / block_y);

    gemm_scale_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), scale.data_ptr<float>(),
        output.data_ptr<float>(), N, M, K
    );

    return output;
}

torch::Tensor batchnorm_hip(torch::Tensor input, torch::Tensor running_mean, torch::Tensor running_var,
                            float eps) {
    auto N = input.size(0);
    auto D = input.size(1);

    auto save_mean = torch::empty_like(running_mean);
    auto save_var = torch::empty_like(running_var);

    const int block_size = 256;
    const int num_blocks = (D + block_size - 1) / block_size;
    const dim3 threads(block_size);
    const dim3 blocks(num_blocks);

    batchnorm_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        save_mean.data_ptr<float>(), save_var.data_ptr<float>(), eps, N, D
    );

    return input;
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
        self.gemm_bias = nn.Parameter(torch.randn(out_features))
        self.scale = nn.Parameter(torch.randn(scale_shape))
        self.bn_running_mean = nn.Parameter(torch.zeros(out_features))
        self.bn_running_var = nn.Parameter(torch.ones(out_features))
        self.eps = eps
        self.momentum = momentum

        self.gemm_scale_batchnorm = gemm_scale_batchnorm

    def forward(self, x):
        x = self.gemm_scale_batchnorm.gemm_scale_hip(x, self.gemm_weight, self.gemm_bias, self.scale)
        x = self.gemm_scale_batchnorm.batchnorm_hip(x, self.bn_running_mean, self.bn_running_var, self.eps)
        return x