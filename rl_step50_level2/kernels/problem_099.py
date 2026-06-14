import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_gelu_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff, sqrtf

// GELU approximation function
__device__ inline float gelu_approx(float x) {
    // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Softmax kernel
__global__ void softmax_kernel(const float* input, float* output, int batch_size, int seq_len) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        int row_offset = batch_idx * seq_len;

        // Find the maximum value for numerical stability
        float max_val = input[row_offset];
        for (int j = 1; j < seq_len; ++j) {
            if (input[row_offset + j] > max_val) {
                max_val = input[row_offset + j];
            }
        }

        // Compute the sum of exponentials
        float sum_exp = 0.0f;
        for (int j = 0; j < seq_len; ++j) {
            sum_exp += expf(input[row_offset + j] - max_val);
        }

        // Compute softmax and store
        for (int j = 0; j < seq_len; ++j) {
            output[row_offset + j] = expf(input[row_offset + j] - max_val) / sum_exp;
        }
    }
}

// Fused kernel for GELU and Softmax
// This kernel takes the output of a matrix multiplication (batch_size, seq_len),
// applies GELU element-wise, and then applies Softmax along dimension 1 (seq_len).
__global__ void gelu_softmax_kernel(const float* matmul_output, float* final_output, int batch_size, int seq_len) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        int row_offset = batch_idx * seq_len;

        // GELU pass
        for (int j = 0; j < seq_len; ++j) {
            final_output[row_offset + j] = gelu_approx(matmul_output[row_offset + j]);
        }

        // Softmax pass on the GELU output
        // Find the maximum value for numerical stability
        float max_val = final_output[row_offset];
        for (int j = 1; j < seq_len; ++j) {
            if (final_output[row_offset + j] > max_val) {
                max_val = final_output[row_offset + j];
            }
        }

        // Compute the sum of exponentials
        float sum_exp = 0.0f;
        for (int j = 0; j < seq_len; ++j) {
            sum_exp += expf(final_output[row_offset + j] - max_val);
        }

        // Compute softmax and store
        for (int j = 0; j < seq_len; ++j) {
            final_output[row_offset + j] = expf(final_output[row_offset + j] - max_val) / sum_exp;
        }
    }
}

// PyTorch wrapper for the fused GELU and Softmax kernel
torch::Tensor gelu_softmax_hip(torch::Tensor matmul_output) {
    TORCH_CHECK(matmul_output.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(matmul_output.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(matmul_output.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(matmul_output.dim() == 2, "Input tensor must be 2-dimensional (batch_size, seq_len)");

    int batch_size = matmul_output.size(0);
    int seq_len = matmul_output.size(1);

    // Create an output tensor of the same shape and type as the input
    auto final_output = torch::empty_like(matmul_output);

    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = batch_size; // One block per row

    // Launch the fused GELU and Softmax kernel
    gelu_softmax_kernel<<<num_blocks, block_size>>>(
        matmul_output.data_ptr<float>(),
        final_output.data_ptr<float>(),
        batch_size,
        seq_len
    );

    return final_output;
}
"""

fused_gelu_softmax = load_inline(
    name="fused_gelu_softmax",
    cpp_sources=matmul_gelu_softmax_cpp_source,
    functions=["gelu_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.linear = nn.Linear(in_features, out_features).cuda()
        self.fused_gelu_softmax = fused_gelu_softmax

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication (PyTorch's optimized implementation)
        x = self.linear(x)

        # 2. Fused GELU and Softmax (custom HIP kernel)
        x = self.fused_gelu_softmax.gelu_softmax_hip(x)
        
        return x