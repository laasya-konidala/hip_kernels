import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for fused GELU and GELU
fused_gelu_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff

// Approximation of GELU using erf
__device__ float gelu_approx(float x) {
    return 0.5f * x * (1.0f + erff(x / sqrtf(2.0f)));
}

__global__ void fused_gelu_gelu_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = in[idx];
        val = gelu_approx(val);
        val = gelu_approx(val);
        out[idx] = val;
    }
}

torch::Tensor fused_gelu_gelu_hip(torch::Tensor in) {
    auto size = in.numel();
    auto out = torch::empty_like(in);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    fused_gelu_gelu_kernel<<<num_blocks, block_size>>>(in.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

fused_gelu_gelu = load_inline(
    name="fused_gelu_gelu",
    cpp_sources=fused_gelu_gelu_cpp_source,
    functions=["fused_gelu_gelu_hip"],
    verbose=True,
)

# Custom HIP kernel for fused LeakyReLU and LeakyReLU
fused_leakyrelu_leakyrelu_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void fused_leakyrelu_leakyrelu_kernel(const float* in, float* out, int size, float negative_slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = in[idx];
        if (val < 0.0f) {
            val *= negative_slope;
        }
        if (val < 0.0f) {
            val *= negative_slope;
        }
        out[idx] = val;
    }
}

torch::Tensor fused_leakyrelu_leakyrelu_hip(torch::Tensor in, float negative_slope) {
    auto size = in.numel();
    auto out = torch::empty_like(in);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    fused_leakyrelu_leakyrelu_kernel<<<num_blocks, block_size>>>(in.data_ptr<float>(), out.data_ptr<float>(), size, negative_slope);

    return out;
}
"""

fused_leakyrelu_leakyrelu = load_inline(
    name="fused_leakyrelu_leakyrelu",
    cpp_sources=fused_leakyrelu_leakyrelu_cpp_source,
    functions=["fused_leakyrelu_leakyrelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a matrix multiplication (Gemm), followed by LogSumExp, then a fused
    pair of LeakyReLU activations, and finally a fused pair of GELU activations using custom HIP kernels."""
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.fused_leakyrelu_leakyrelu = fused_leakyrelu_leakyrelu
        self.fused_gelu_gelu = fused_gelu_gelu

    def forward(self, x):
        # Gemm (nn.Linear)
        x = self.linear(x)
        
        # LogSumExp
        x = torch.logsumexp(x, dim=1, keepdim=True)
        
        # Fused LeakyReLU and LeakyReLU
        x = self.fused_leakyrelu_leakyrelu.fused_leakyrelu_leakyrelu_hip(x, 0.01)
        
        # Fused GELU and GELU
        x = self.fused_gelu_gelu.fused_gelu_gelu_hip(x)
        
        return x