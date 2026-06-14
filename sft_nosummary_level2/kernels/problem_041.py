import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_batchnorm_gelu_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, sqrtf

__global__ void gemm_batchnorm_gelu_relu_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, float* running_mean, float* running_var,
    float eps, int batch_size, int in_features, int out_features) {

    int out_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (out_idx < out_features) {
        float sum = 0.0f;
        for (int i = 0; i < batch_size; ++i) {
            sum += input[i * in_features + out_idx];
        }
        running_mean[out_idx] = sum / batch_size;

        sum = 0.0f;
        for (int i = 0; i < batch_size; ++i) {
            float diff = input[i * in_features + out_idx] - running_mean[out_idx];
            sum += diff * diff;
        }
        running_var[out_idx] = sum / batch_size;

        float gamma = weight[out_idx];
        float beta = bias[out_idx];

        for (int i = 0; i < batch_size; ++i) {
            float x = input[i * in_features + out_idx];
            float normalized_x = (x - running_mean[out_idx]) / sqrtf(running_var[out_idx] + eps);
            float gelu_val = 0.5f * x * (1.0f + erff(x / sqrtf(2.0f)));
            float relu_val = (gelu_val > 0.0f) ? gelu_val : 0.0f;
            output[i * out_features + out_idx] = gamma * normalized_x + beta + relu_val;
        }
    }
}

torch::Tensor gemm_batchnorm_gelu_relu_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, float eps) {

    auto batch_size = input.size(0);
    auto in_features = input.size(1);
    auto out_features = weight.size(0);

    auto output = torch::empty({batch_size, out_features}, input.options());

    const int block_size = 256;
    const int num_blocks = (out_features + block_size - 1) / block_size;

    gemm_batchnorm_gelu_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        eps, batch_size, in_features, out_features);

    return output;
}
"""

gemm_batchnorm_gelu_relu = load_inline(
    name="gemm_batchnorm_gelu_relu",
    cpp_sources=gemm_batchnorm_gelu_relu_cpp_source,
    functions=["gemm_batchnorm_gelu_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.batch_norm = nn.BatchNorm1d(out_features)
        self.gemm_batchnorm_gelu_relu = gemm_batchnorm_gelu_relu

    def forward(self, x):
        x = self.gemm(x)
        x = self.batch_norm(x)
        x = torch.nn.functional.gelu(x)
        x = torch.relu(x)
        
        # Call the fused HIP kernel
        return self.gemm_batchnorm_gelu_relu.gemm_batchnorm_gelu_relu_hip(
            x, self.gemm.weight, self.gemm.bias,
            self.batch_norm.running_mean, self.batch_norm.running_var, self.batch_norm.eps
        )