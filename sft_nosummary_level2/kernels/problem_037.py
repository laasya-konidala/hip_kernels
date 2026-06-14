import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_swish_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void matmul_swish_sum_kernel(const float* input, const float* weight, const float* bias, float* output,
                                         int batch_size, int in_features, int out_features) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        float sum[out_features];
        #pragma unroll
        for (int i = 0; i < out_features; ++i) {
            sum[i] = 0.0f;
        }

        #pragma unroll
        for (int k = 0; k < in_features; ++k) {
            float val_input = input[batch_idx * in_features + k];
            #pragma unroll
            for (int i = 0; i < out_features; ++i) {
                sum[i] += val_input * weight[i * in_features + k];
            }
        }

        #pragma unroll
        for (int i = 0; i < out_features; ++i) {
            float sigmoid_val = 1.0f / (1.0f + expf(-sum[i]));
            output[batch_idx * out_features + i] = sigmoid_val * sum[i] + bias[i];
        }
    }
}

torch::Tensor matmul_swish_sum_hip(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    auto batch_size = input.size(0);
    auto in_features = input.size(1);
    auto out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    const int block_size = 256;
    const int num_blocks = batch_size;

    matmul_swish_sum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features
    );

    return output;
}
"""

matmul_swish_sum = load_inline(
    name="matmul_swish_sum",
    cpp_sources=matmul_swish_sum_cpp_source,
    functions=["matmul_swish_sum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.group_norm = nn.GroupNorm(num_groups, out_features)
        self.matmul_swish_sum = matmul_swish_sum

    def forward(self, x):
        x = self.matmul_swish_sum.matmul_swish_sum_hip(x, self.weight, self.bias)
        x = self.group_norm(x)
        return x