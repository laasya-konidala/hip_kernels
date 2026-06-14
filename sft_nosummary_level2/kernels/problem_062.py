import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void matmul_kernel(const float* a, const float* b, float* c, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += a[row * K + k] * b[k * N + col];
        }
        c[row * N + col] = sum;
    }
}

torch::Tensor matmul_hip(torch::Tensor a, torch::Tensor b) {
    auto M = a.size(0);
    auto K = a.size(1);
    auto N = b.size(1);

    auto out = torch::empty({M, N}, a.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    matmul_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), M, K, N);

    return out;
}
"""

group_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void group_norm_kernel(const float* x, float* out, float* gamma, float* beta, int B, int G, int C_per_G, int W, float eps) {
    int b_idx = blockIdx.x;
    int g_idx = blockIdx.y;

    if (b_idx < B && g_idx < G) {
        float mean_sum = 0.0f;
        float var_sum = 0.0f;
        int total_elements_in_group = C_per_G * W;

        for (int c_offset = 0; c_offset < C_per_G; ++c_offset) {
            int c_global = g_idx * C_per_G + c_offset;
            for (int w = 0; w < W; ++w) {
                int idx = b_idx * G * C_per_G * W + g_idx * C_per_G * W + c_offset * W + w;
                mean_sum += x[idx];
                var_sum += x[idx] * x[idx];
            }
        }

        mean_sum /= total_elements_in_group;
        var_sum /= total_elements_in_group;
        float std_dev = sqrtf(var_sum - mean_sum * mean_sum + eps);

        for (int c_offset = 0; c_offset < C_per_G; ++c_offset) {
            int c_global = g_idx * C_per_G + c_offset;
            for (int w = 0; w < W; ++w) {
                int idx = b_idx * G * C_per_G * W + g_idx * C_per_G * W + c_offset * W + w;
                out[idx] = (x[idx] - mean_sum) / std_dev;
                if (gamma != nullptr) {
                    out[idx] *= gamma[c_global];
                }
                if (beta != nullptr) {
                    out[idx] += beta[c_global];
                }
            }
        }
    }
}

torch::Tensor group_norm_hip(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, int G, float eps) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto W = x.size(2);

    int C_per_G = C / G;
    auto out = torch::empty_like(x);

    dim3 threads(1, 1);
    dim3 blocks(B, G);

    group_norm_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        gamma.is_cuda() ? gamma.data_ptr<float>() : nullptr,
        beta.is_cuda() ? beta.data_ptr<float>() : nullptr,
        B, G, C_per_G, W, eps
    );

    return out;
}
"""

leaky_relu_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void leaky_relu_kernel(const float* x, float* out, float negative_slope, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = (x[idx] > 0.0f) ? x[idx] : x[idx] * negative_slope;
    }
}

torch::Tensor leaky_relu_hip(torch::Tensor x, float negative_slope) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    leaky_relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), negative_slope, size);

    return out;
}
"""

elementwise_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::empty_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

matmul = load_inline(
    name="matmul",
    cpp_sources=matmul_cpp_source,
    functions=["matmul_hip"],
    verbose=True,
)

group_norm = load_inline(
    name="group_norm",
    cpp_sources=group_norm_cpp_source,
    functions=["group_norm_hip"],
    verbose=True,
)

leaky_relu = load_inline(
    name="leaky_relu",
    cpp_sources=leaky_relu_cpp_source,
    functions=["leaky_relu_hip"],
    verbose=True,
)

elementwise_add = load_inline(
    name="elementwise_add",
    cpp_sources=elementwise_add_cpp_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super(ModelNew, self).__init__()
        self.fc = nn.Linear(input_size, hidden_size)
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps)
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope)
        
        self.matmul_op = matmul
        self.group_norm_op = group_norm
        self.leaky_relu_op = leaky_relu
        self.elementwise_add_op = elementwise_add

    def forward(self, x):
        x = self.fc(x)
        
        # Reshape for GroupNorm
        B, H = x.shape
        G = self.gn.num_groups
        C_per_G = H // G
        x = x.view(B, G, C_per_G)
        
        # Call custom GroupNorm kernel
        x = self.group_norm_op.group_norm_hip(x, self.gn.weight, self.gn.bias, G, self.gn.eps)
        
        # Reshape back
        x = x.view(B, H)
        
        # Call custom LeakyReLU kernel
        x = self.leaky_relu_op.leaky_relu_hip(x, self.leaky_relu.negative_slope)
        
        # Call custom element-wise add kernel
        x = self.elementwise_add_op.elementwise_add_hip(x, x)
        
        return x