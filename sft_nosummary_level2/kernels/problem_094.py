import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_biasadd_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void gemm_biasadd_kernel(const float* a, const float* b, const float* bias, float* out,
                                   int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += a[row * K + k] * b[k * N + col];
        }
        sum += bias[col];
        out[row * N + col] = sum;
    }
}

torch::Tensor gemm_biasadd_hip(torch::Tensor a, torch::Tensor b, torch::Tensor bias) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda() && bias.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(a.is_floating_point() && b.is_floating_point() && bias.is_floating_point(), "Inputs must be floating-point tensors");
    TORCH_CHECK(a.dtype() == torch::kFloat32 && b.dtype() == torch::kFloat32 && bias.dtype() == torch::kFloat32, "Inputs must be float32");

    int M = a.size(0);
    int K = a.size(1);
    int N = b.size(1);

    TORCH_CHECK(a.size(1) == b.size(0), "Matrix dimensions mismatch for multiplication");
    TORCH_CHECK(bias.size(0) == N, "Bias dimension mismatch for addition");

    auto out = torch::empty({M, N}, a.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    gemm_biasadd_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(), M, K, N);

    return out;
}
"""

gemm_biasadd = load_inline(
    name="gemm_biasadd",
    cpp_sources=gemm_biasadd_cpp_source,
    functions=["gemm_biasadd_hip"],
    verbose=True,
)

hardtanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void hardtanh_kernel(float* out, const float* in, float min_val, float max_val, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(min_val, fminf(in[idx], max_val));
    }
}

torch::Tensor hardtanh_hip(torch::Tensor in, float min_val, float max_val) {
    auto size = in.numel();
    auto out = torch::empty_like(in);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hardtanh_kernel<<<num_blocks, block_size>>>(out.data_ptr<float>(), in.data_ptr<float>(), min_val, max_val, size);

    return out;
}
"""

hardtanh = load_inline(
    name="hardtanh",
    cpp_sources=hardtanh_cpp_source,
    functions=["hardtanh_hip"],
    verbose=True,
)

mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For tanhf, expf, logf

__global__ void mish_kernel(float* out, const float* in, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float x = in[idx];
        out[idx] = x * tanhf(expf(x));
    }
}

torch::Tensor mish_hip(torch::Tensor in) {
    auto size = in.numel();
    auto out = torch::empty_like(in);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    mish_kernel<<<num_blocks, block_size>>>(out.data_ptr<float>(), in.data_ptr<float>(), size);

    return out;
}
"""

mish = load_inline(
    name="mish",
    cpp_sources=mish_cpp_source,
    functions=["mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """A model that performs a GEMM, BiasAdd, Hardtanh, Mish, and GroupNorm operations in sequence."""
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        
        # Initialize weights and bias for GEMM and BiasAdd
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        
        # Initialize GroupNorm
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features)
        
        # Load custom HIP kernels
        self.gemm_biasadd = gemm_biasadd
        self.hardtanh = hardtanh
        self.mish = mish

    def forward(self, x):
        # Perform GEMM (nn.Linear) and BiasAdd using custom kernel
        x = self.gemm_biasadd.gemm_biasadd_hip(x, self.weight.t(), self.bias)
        
        # Apply Hardtanh activation using custom kernel
        x = self.hardtanh.hardtanh_hip(x, -1.0, 1.0) # Default Hardtanh parameters
        
        # Apply Mish activation using custom kernel
        x = self.mish.mish_hip(x)
        
        # Apply GroupNorm
        x = self.groupnorm(x)
        
        return x