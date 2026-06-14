import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_add_swish_tanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, tanhf, erff

// Fused kernel for element-wise addition, Swish, Tanh, and GELU activations.
// This kernel takes the output of a matmul (N, M), a 1D parameter (M),
// performs x = x + param, then applies the sequence of activations:
// 1. Swish: x * sigmoid(x)
// 2. Tanh: tanh(x)
// 3. GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
__global__ void matmul_add_swish_tanh_gelu_kernel(
    const float* matmul_out, const float* add_value, float* out, int N, int M) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * M) {
        float val = matmul_out[idx];
        
        // Get the corresponding add_value. Since add_value is (M,), it needs to be broadcasted.
        // For a flattened index 'idx' in a (N, M) tensor, the column index is 'idx % M'.
        val += add_value[idx % M];

        // 1. Swish: x * sigmoid(x)
        float swish_val = val * (1.0f / (1.0f + expf(-val)));

        // 2. Tanh: tanh(swish_val)
        float tanh_val = tanhf(swish_val);

        // 3. GELU: 0.5 * tanh_val * (1 + erf(tanh_val / sqrt(2)))
        // Using approximation: GELU(x) ≈ 0.5 * x * (1 + erf(x / sqrt(2)))
        float gelu_val = 0.5f * tanh_val * (1.0f + erff(tanh_val * 0.70710678118f)); // 0.70710678118f is 1/sqrt(2)

        out[idx] = gelu_val;
    }
}

torch::Tensor matmul_add_swish_tanh_gelu_hip(torch::Tensor matmul_out, torch::Tensor add_value) {
    auto N = matmul_out.size(0);
    auto M = matmul_out.size(1);
    auto out = torch::empty_like(matmul_out);

    const int block_size = 256;
    const int num_blocks = (N * M + block_size - 1) / block_size;

    matmul_add_swish_tanh_gelu_kernel<<<num_blocks, block_size>>>(
        matmul_out.data_ptr<float>(), add_value.data_ptr<float>(), out.data_ptr<float>(), N, M);

    return out;
}
"""

matmul_add_swish_tanh_gelu = load_inline(
    name="matmul_add_swish_tanh_gelu",
    cpp_sources=matmul_add_swish_tanh_cpp_source,
    functions=["matmul_add_swish_tanh_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, add_value_shape):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features)
        self.add_value = nn.Parameter(torch.randn(add_value_shape))
        self.fused_op = matmul_add_swish_tanh_gelu

    def forward(self, x):
        x = self.matmul(x)
        # The fused kernel handles the addition, Swish, Tanh, and GELU.
        x = self.fused_op.matmul_add_swish_tanh_gelu_hip(x, self.add_value)
        
        # The original sequence also had a Hardtanh, which is not fused.
        # It remains as a separate PyTorch operation.
        x = torch.nn.functional.hardtanh(x, min_val=-1, max_val=1)
        return x