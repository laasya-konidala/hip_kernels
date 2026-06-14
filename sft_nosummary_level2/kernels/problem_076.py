import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

fused_gemm_bias_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <algorithm> // For fmaxf

__global__ void fused_gemm_bias_relu_kernel(
    const float* A, // Input matrix (batch_size, in_features)
    const float* B, // Weight matrix (out_features, in_features)
    const float* bias, // Bias vector (out_features,)
    float* C, // Output matrix (batch_size, out_features)
    int batch_size,
    int in_features,
    int out_features) {

    int row_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int col_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (row_idx < batch_size && col_idx < out_features) {
        float sum = 0.0f;
        for (int k = 0; k < in_features; ++k) {
            sum += A[row_idx * in_features + k] * B[col_idx * in_features + k];
        }
        sum += bias[col_idx];
        C[row_idx * out_features + col_idx] = fmaxf(0.0f, sum);
    }
}

torch::Tensor fused_gemm_bias_relu_hip(
    torch::Tensor A,
    torch::Tensor B,
    torch::Tensor bias) {

    // Ensure tensors are on the same device and are contiguous
    A = A.contiguous();
    B = B.contiguous();
    bias = bias.contiguous();

    auto batch_size = A.size(0);
    auto in_features = A.size(1);
    auto out_features = B.size(0);

    auto C = torch::empty({batch_size, out_features}, A.options());

    const int TILE_DIM_X = 32; // Threads per block in X dimension
    const int TILE_DIM_Y = 32; // Threads per block in Y dimension

    dim3 threads(TILE_DIM_X, TILE_DIM_Y);
    dim3 blocks((out_features + TILE_DIM_X - 1) / TILE_DIM_X, (batch_size + TILE_DIM_Y - 1) / TILE_DIM_Y);

    fused_gemm_bias_relu_kernel<<<blocks, threads>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        bias.data_ptr<float>(),
        C.data_ptr<float>(),
        batch_size,
        in_features,
        out_features);

    return C;
}
"""

fused_gemm_bias_relu = load_inline(
    name="fused_gemm_bias_relu",
    cpp_sources=fused_gemm_bias_relu_cpp_source,
    functions=["fused_gemm_bias_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super(ModelNew, self).__init__()
        self.gemm_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.fused_op = fused_gemm_bias_relu

    def forward(self, x):
        x = self.fused_op.fused_gemm_bias_relu_hip(x, self.gemm_weight, self.bias)
        return x