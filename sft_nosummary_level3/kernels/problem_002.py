import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void matmul_relu_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[row * K + k_idx] * B[k_idx * N + col];
        }
        C[row * N + col] = (sum > 0.0f) ? sum : 0.0f;
    }
}

torch::Tensor matmul_relu_hip(torch::Tensor A, torch::Tensor B) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(A.is_floating_point() && B.is_floating_point(), "Inputs must be floating-point tensors");
    TORCH_CHECK(A.dtype() == torch::kFloat32 && B.dtype() == torch::kFloat32, "Inputs must be float32");

    TORCH_CHECK(K == B.size(0), "Inner dimensions (K) must match for matrix multiplication");

    auto C = torch::empty({M, N}, A.options());

    const int TILE_DIM = 16;
    dim3 threads(TILE_DIM, TILE_DIM);
    dim3 blocks((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    matmul_relu_kernel<<<blocks, threads>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);

    return C;
}
"""

matmul_relu = load_inline(
    name="matmul_relu",
    cpp_sources=matmul_relu_cpp_source,
    functions=["matmul_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        super(ModelNew, self).__init__()
        
        self.layers = nn.ModuleList()
        current_input_size = input_size
        
        for hidden_size in hidden_layer_sizes:
            # Create a custom fused Linear + ReLU layer using the HIP kernel
            self.layers.append(nn.Linear(current_input_size, hidden_size))
            self.layers.append(CustomFusedLinearReLU(self.layers[-1].weight, self.layers[-1].bias))
            current_input_size = hidden_size
        
        self.layers.append(nn.Linear(current_input_size, output_size))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

class CustomFusedLinearReLU(nn.Module):
    def __init__(self, weight, bias):
        super(CustomFusedLinearReLU, self).__init__()
        self.weight = weight
        self.bias = bias
        self.fused_op = matmul_relu

    def forward(self, x):
        # Use the custom HIP kernel for matmul + relu
        return self.fused_op.matmul_relu_hip(x, self.weight.t()).add_(self.bias)