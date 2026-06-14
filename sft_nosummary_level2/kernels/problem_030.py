import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[row * K + k_idx] * B[k_idx * N + col];
        }
        C[row * N + col] = sum;
    }
}

torch::Tensor gemm_hip(torch::Tensor A, torch::Tensor B) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto C = torch::empty({M, N}, A.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    gemm_kernel<<<blocks, threads>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    return C;
}
"""

group_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void group_norm_kernel(const float* x, float* out, float* gamma, float* beta,
                                  int B, int C, int H, int W, int G) {
    int b_idx = blockIdx.x;
    int g_idx = blockIdx.y;

    if (b_idx < B && g_idx < G) {
        int C_per_group = C / G;
        int start_channel = g_idx * C_per_group;

        float mean_sum = 0.0f;
        float var_sum = 0.0f;
        int total_elements_in_group = C_per_group * H * W;

        for (int c_offset = 0; c_offset < C_per_group; ++c_offset) {
            int c_global = start_channel + c_offset;
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    float val = x[b_idx * C * H * W + c_global * H * W + h * W + w];
                    mean_sum += val;
                    var_sum += val * val;
                }
            }
        }

        float mean_val = mean_sum / total_elements_in_group;
        float var_val = var_sum / total_elements_in_group;
        float std_dev_val = sqrtf(var_val + 1e-5f); // epsilon is typically 1e-5 for GroupNorm

        for (int c_offset = 0; c_offset < C_per_group; ++c_offset) {
            int c_global = start_channel + c_offset;
            for (int h = 0; h < H; ++h) {
                for (int w = 0; w < W; ++w) {
                    float val = x[b_idx * C * H * W + c_global * H * W + h * W + w];
                    out[b_idx * C * H * W + c_global * H * W + h * W + w] =
                        (val - mean_val) / std_dev_val * gamma[c_global] + beta[c_global];
                }
            }
        }
    }
}

torch::Tensor group_norm_hip(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int G) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto out = torch::empty_like(x);

    dim3 threads(1, 1);
    dim3 blocks(B, G);

    group_norm_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        B, C, H, W, G
    );

    return out;
}
"""

hardtanh_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void hardtanh_kernel(const float* x, float* out, float min_val, float max_val, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(min_val, fminf(x[idx], max_val));
    }
}

torch::Tensor hardtanh_hip(torch::Tensor x, float min_val, float max_val) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hardtanh_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), min_val, max_val, size);

    return out;
}
"""

gemm = load_inline(
    name="gemm",
    cpp_sources=gemm_cpp_source,
    functions=["gemm_hip"],
    verbose=True,
)

group_norm = load_inline(
    name="group_norm",
    cpp_sources=group_norm_cpp_source,
    functions=["group_norm_hip"],
    verbose=True,
)

hardtanh = load_inline(
    name="hardtanh",
    cpp_sources=hardtanh_cpp_source,
    functions=["hardtanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        self.gemm_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.gemm_bias = nn.Parameter(torch.randn(out_features))
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max

        self.gemm_op = gemm
        self.group_norm_op = group_norm
        self.hardtanh_op = hardtanh

    def forward(self, x):
        # Reshape input for GEMM: (batch_size, in_features) -> (batch_size, 1, 1, in_features)
        x = x.view(x.size(0), 1, 1, -1)

        # Perform GEMM: (batch_size, 1, 1, in_features) @ (out_features, in_features) -> (batch_size, 1, 1, out_features)
        x = self.gemm_op.gemm_hip(self.gemm_weight, x.transpose(1, 3)).transpose(1, 3)
        x = x + self.gemm_bias.view(1, -1, 1, 1)

        # Reshape for GroupNorm: (batch_size, 1, 1, out_features) -> (batch_size, out_features, 1, 1)
        x = x.squeeze(2).squeeze(2)

        # Apply GroupNorm
        x = self.group_norm_op.group_norm_hip(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups)

        # Reshape back for Hardtanh: (batch_size, out_features) -> (batch_size, out_features, 1, 1)
        x = x.view(x.size(0), x.size(1), 1, 1)

        # Apply Hardtanh
        x = self.hardtanh_op.hardtanh_hip(x, self.hardtanh_min, self.hardtanh_max)

        # Squeeze the output to match the original shape: (batch_size, out_features, 1, 1) -> (batch_size, out_features)
        return x.squeeze(2).squeeze(2)