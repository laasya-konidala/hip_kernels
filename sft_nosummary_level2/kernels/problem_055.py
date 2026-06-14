import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_maxpool_sum_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void fused_matmul_maxpool_sum_scale_kernel(
    const float* input, const float* weight, float* output,
    int batch_size, int in_features, int out_features, int kernel_size, float scale_factor) {

    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        // Each thread processes one output element (batch_idx, out_feature_idx)
        for (int out_feature_idx = threadIdx.x; out_feature_idx < out_features; out_feature_idx += blockDim.x) {
            float current_sum = 0.0f;
            // Perform matmul and then maxpooling within the same loop
            for (int i = 0; i < in_features; ++i) {
                float val = input[batch_idx * in_features + i] * weight[out_feature_idx * in_features + i];
                // Simulate MaxPool1d with kernel_size=2 by keeping track of max values
                // This effectively reduces the sequence length by half (assuming even in_features)
                if (i % 2 == 0) {
                    current_sum += fmaxf(val, input[batch_idx * in_features + i + 1] * weight[out_feature_idx * in_features + i + 1]);
                }
            }
            // Final sum and scale
            output[batch_idx * out_features + out_feature_idx] = current_sum * scale_factor;
        }
    }
}

torch::Tensor fused_matmul_maxpool_sum_scale_hip(
    torch::Tensor input, torch::Tensor weight, int kernel_size, float scale_factor) {

    auto batch_size = input.size(0);
    auto in_features = input.size(1);
    auto out_features = weight.size(0);

    // Ensure input and weight dimensions match expected values
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2D (batch_size, in_features)");
    TORCH_CHECK(weight.dim() == 2, "Weight tensor must be 2D (out_features, in_features)");
    TORCH_CHECK(input.size(1) == weight.size(1), "Input features must match weight features");
    TORCH_CHECK(kernel_size == 2, "This kernel only supports kernel_size=2 for MaxPool1d");

    auto output = torch::empty({batch_size, out_features}, input.options());

    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = batch_size;

    fused_matmul_maxpool_sum_scale_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, in_features, out_features, kernel_size, scale_factor);

    return output;
}
"""

fused_ops = load_inline(
    name="fused_matmul_maxpool_sum_scale",
    cpp_sources=matmul_maxpool_sum_scale_cpp_source,
    functions=["fused_matmul_maxpool_sum_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        self.fused_ops = fused_ops

    def forward(self, x):
        # Call the fused HIP kernel for matmul, maxpool, sum, and scale
        return self.fused_ops.fused_matmul_maxpool_sum_scale_hip(x, self.weight, self.kernel_size, self.scale_factor)