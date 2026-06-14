import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_bn_bias_divide_swish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void matmul_bn_bias_divide_swish_kernel(
    const float* input, const float* weight, const float* bias, float* out,
    int batch_size, int in_features, int out_features, float bn_mean, float bn_var, float divide_value) {
    
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (n_idx < batch_size) {
        float sum = 0.0f;
        for (int k = 0; k < in_features; ++k) {
            sum += input[n_idx * in_features + k] * weight[k * out_features + n_idx];
        }

        // BatchNorm: (sum - bn_mean) / sqrt(bn_var)
        float normalized_sum = (sum - bn_mean) / sqrtf(bn_var);
        
        // BiasAdd: normalized_sum + bias
        normalized_sum += bias[0]; // Assuming bias_shape is (1,) and it's broadcasted
        
        // Divide: normalized_sum / divide_value
        normalized_sum /= divide_value;
        
        // Swish: normalized_sum * sigmoid(normalized_sum)
        float sigmoid_val = 1.0f / (1.0f + expf(-normalized_sum));
        out[n_idx] = normalized_sum * sigmoid_val;
    }
}

torch::Tensor matmul_bn_bias_divide_swish_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float bn_mean, float bn_var, float divide_value) {
    
    auto batch_size = input.size(0);
    auto in_features = input.size(1);
    auto out_features = weight.size(1);
    auto out = torch::empty({batch_size, out_features}, input.options());

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    matmul_bn_bias_divide_swish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        batch_size, in_features, out_features, bn_mean, bn_var, divide_value);

    return out;
}
"""

matmul_bn_bias_divide_swish = load_inline(
    name="matmul_bn_bias_divide_swish",
    cpp_sources=matmul_bn_bias_divide_swish_cpp_source,
    functions=["matmul_bn_bias_divide_swish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super(ModelNew, self).__init__()
        self.matmul_weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.divide_value = divide_value
        self.bn_mean = 0.0
        self.bn_var = 1.0

    def forward(self, x):
        # Update BN statistics if training
        if self.training:
            self.bn.train()
            x = self.matmul(x)
            x = self.bn(x)
            self.bn_mean = self.bn.running_mean.item()
            self.bn_var = self.bn.running_var.item()
        else:
            self.bn.eval()
            # Call the fused HIP kernel
            return matmul_bn_bias_divide_swish.matmul_bn_bias_divide_swish_hip(
                x, self.matmul_weight, self.bias, self.bn_mean, self.bn_var, self.divide_value)