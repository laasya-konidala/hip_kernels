import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_swish_divide_clamp_tanh_clamp_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, tanhf, fmaxf, fminf

__global__ void gemm_swish_divide_clamp_tanh_clamp_kernel(
    const float* a, const float* b, const float* bias, float* out,
    int M, int N, int K) {
    
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += a[row * K + k] * b[k * N + col];
        }
        if (bias != nullptr) {
            sum += bias[col];
        }

        // Swish activation: x * sigmoid(x)
        float swish_val = sum * (1.0f / (1.0f + expf(-sum)));
        
        // Divide by 2.0
        float divided_val = swish_val / 2.0f;
        
        // Clamp between -1 and 1
        float clamped_val1 = fmaxf(-1.0f, fminf(1.0f, divided_val));
        
        // Tanh activation
        float tanh_val = tanhf(clamped_val1);
        
        // Clamp between -1 and 1 (tanh output is already between -1 and 1, but this is a no-op)
        float clamped_val2 = fmaxf(-1.0f, fminf(1.0f, tanh_val));
        
        out[row * N + col] = clamped_val2;
    }
}

torch::Tensor gemm_swish_divide_clamp_tanh_clamp_hip(
    torch::Tensor a, torch::Tensor b, torch::optional<torch::Tensor> bias) {
    
    auto M = a.size(0);
    auto K = a.size(1);
    auto N = b.size(1);

    auto out = torch::empty({M, N}, a.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    hipLaunchKernelGGL(gemm_swish_divide_clamp_tanh_clamp_kernel,
                       blocks, threads, 0, 0,
                       a.data_ptr<float>(), b.data_ptr<float>(),
                       bias.has_value() ? bias.value().data_ptr<float>() : nullptr,
                       out.data_ptr<float>(), M, N, K);

    return out;
}
"""

gemm_swish_divide_clamp_tanh_clamp = load_inline(
    name="gemm_swish_divide_clamp_tanh_clamp",
    cpp_sources=gemm_swish_divide_clamp_tanh_clamp_cpp_source,
    functions=["gemm_swish_divide_clamp_tanh_clamp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features)) if bias else None
        self.gemm_swish_divide_clamp_tanh_clamp = gemm_swish_divide_clamp_tanh_clamp

    def forward(self, x):
        if self.bias is not None:
            return self.gemm_swish_divide_clamp_tanh_clamp.gemm_swish_divide_clamp_tanh_clamp_hip(x, self.weight.t(), self.bias)
        else:
            return self.gemm_swish_divide_clamp_tanh_clamp.gemm_swish_divide_clamp_tanh_clamp_hip(x, self.weight.t(), torch.empty(0))