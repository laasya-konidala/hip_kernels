import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_groupnorm_min_biasadd_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath>
#include <float.h>

__global__ void gemm_kernel(const float* a, const float* b, float* c, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += a[row * K + k_idx] * b[k_idx * N + col];
        }
        c[row * N + col] = sum;
    }
}

__global__ void group_norm_kernel(const float* x, float* out, float* gamma, float* beta, int B, int C, int H, int W, int G) {
    int g_idx = blockIdx.x;
    int G_per_block = gridDim.x;

    if (g_idx < G) {
        int C_per_group = C / G;
        int start_channel = g_idx * C_per_group;

        float mean_sum = 0.0f;
        float var_sum = 0.0f;
        int total_elements_in_group = B * H * W * C_per_group;

        for (int idx = g_idx; idx < total_elements_in_group; idx += G_per_block) {
            mean_sum += x[idx];
            var_sum += x[idx] * x[idx];
        }

        float mean_val, var_val;
        hipReduceSum(mean_sum, mean_val, total_elements_in_group);
        hipReduceSum(var_sum, var_val, total_elements_in_group);

        mean_val /= total_elements_in_group;
        var_val /= total_elements_in_group;
        float std_dev_val = sqrtf(fmaxf(0.0f, var_val));

        for (int idx = g_idx; idx < total_elements_in_group; idx += G_per_block) {
            out[idx] = (x[idx] - mean_val) / std_dev_val;
        }
    }
}

__global__ void min_kernel(const float* x, float* out, int B, int C, int H, int W) {
    int b_idx = blockIdx.x;
    int B_per_block = gridDim.x;

    if (b_idx < B) {
        float min_val = FLT_MAX;
        for (int c_idx = 0; c_idx < C; ++c_idx) {
            for (int h_idx = 0; h_idx < H; ++h_idx) {
                for (int w_idx = 0; w_idx < W; ++w_idx) {
                    int idx = b_idx * C * H * W + c_idx * H * W + h_idx * W + w_idx;
                    min_val = fminf(min_val, x[idx]);
                }
            }
        }
        out[b_idx * H * W + 0] = min_val; // Store in (B, 1, 1) format
    }
}

__global__ void bias_add_kernel(const float* x, const float* bias, float* out, int B, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * C * H * W;

    if (idx < total_elements) {
        int b_idx = idx / (C * H * W);
        out[idx] = x[idx] + bias[b_idx];
    }
}

torch::Tensor gemm_hip(torch::Tensor a, torch::Tensor b) {
    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);

    auto c = torch::empty({M, N}, a.options());

    const int block_size_x = 32;
    const int block_size_y = 32;
    const dim3 block_dim(block_size_x, block_size_y);
    const dim3 grid_dim((N + block_size_x - 1) / block_size_x, (M + block_size_y - 1) / block_size_y);

    gemm_kernel<<<grid_dim, block_dim>>>(a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(), M, N, K);
    return c;
}

torch::Tensor group_norm_hip(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int G) {
    int B = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    auto out = torch::empty_like(x);

    const int G_per_block = 256; // Number of groups processed per block
    const dim3 grid_dim(G_per_block);
    const dim3 block_dim(256); // Threads per block for reduction

    group_norm_kernel<<<grid_dim, block_dim>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        B, C, H, W, G
    );
    return out;
}

torch::Tensor min_hip(torch::Tensor x) {
    int B = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    auto out = torch::empty({B, 1, 1}, x.options());

    const int B_per_block = 256; // Number of batches processed per block
    const dim3 grid_dim(B_per_block);
    const dim3 block_dim(256); // Threads per block

    min_kernel<<<grid_dim, block_dim>>>(x.data_ptr<float>(), out.data_ptr<float>(), B, C, H, W);
    return out;
}

torch::Tensor bias_add_hip(torch::Tensor x, torch::Tensor bias) {
    int B = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int total_elements = B * C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    bias_add_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), B, C, H, W);
    return out;
}
"""

gemm_groupnorm_min_biasadd = load_inline(
    name="gemm_groupnorm_min_biasadd",
    cpp_sources=gemm_groupnorm_min_biasadd_cpp_source,
    functions=["gemm_hip", "group_norm_hip", "min_hip", "bias_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.gemm_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.gemm_bias = nn.Parameter(torch.randn(out_features))
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.bias = nn.Parameter(torch.randn(bias_shape))

        self.gemm_op = gemm_groupnorm_min_biasadd
        self.group_norm_op = gemm_groupnorm_min_biasadd
        self.min_op = gemm_groupnorm_min_biasadd
        self.bias_add_op = gemm_groupnorm_min_biasadd

    def forward(self, x):
        # Perform GEMM
        x = self.gemm_op.gemm_hip(x, self.gemm_weight.t()) + self.gemm_bias

        # Reshape for GroupNorm (B, C, 1, 1) -> (B, C, H, W)
        B, C = x.size(0), x.size(1)
        x = x.view(B, C, 1, 1)

        # Perform GroupNorm
        x = self.group_norm_op.group_norm_hip(x, self.group_norm.weight, self.group_norm.bias, self.group_norm.num_groups)

        # Perform Min operation
        x = self.min_op.min_hip(x)

        # Perform Bias addition
        x = self.bias_add_op.bias_add_hip(x, self.bias)

        return x