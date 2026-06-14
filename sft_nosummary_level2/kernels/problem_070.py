import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_sigmoid_scaling_residualadd_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void gemm_sigmoid_scaling_residualadd_kernel(
    const float* input, const float* weight, const float* bias,
    float* output, float scaling_factor, int batch_size, int input_size, int hidden_size) {
    
    int batch_idx = blockIdx.y;
    int hidden_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx < batch_size && hidden_idx < hidden_size) {
        float sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            sum += input[batch_idx * input_size + k] * weight[hidden_idx * input_size + k];
        }
        if (bias != nullptr) {
            sum += bias[hidden_idx];
        }

        float sigmoid_val = 1.0f / (1.0f + expf(-sum));
        float scaled_val = sigmoid_val * scaling_factor;
        output[batch_idx * hidden_size + hidden_idx] = scaled_val + sum;
    }
}

torch::Tensor gemm_sigmoid_scaling_residualadd_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias, float scaling_factor) {
    
    auto batch_size = input.size(0);
    auto input_size = input.size(1);
    auto hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, hidden_size}, input.options());

    const int block_size = 256;
    const int num_blocks_x = (hidden_size + block_size - 1) / block_size;
    const int num_blocks_y = batch_size;

    dim3 grid_dim(num_blocks_x, num_blocks_y);
    dim3 block_dim(block_size);

    gemm_sigmoid_scaling_residualadd_kernel<<<grid_dim, block_dim>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.data_ptr<float>(),
        output.data_ptr<float>(), scaling_factor, batch_size, input_size, hidden_size);

    return output;
}
"""

gemm_sigmoid_scaling_residualadd = load_inline(
    name="gemm_sigmoid_scaling_residualadd",
    cpp_sources=gemm_sigmoid_scaling_residualadd_cpp_source,
    functions=["gemm_sigmoid_scaling_residualadd_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(input_size, hidden_size)
        self.scaling_factor = scaling_factor
        self.gemm_sigmoid_scaling_residualadd = gemm_sigmoid_scaling_residualadd

    def forward(self, x):
        # Extract parameters from the nn.Linear layer
        weight = self.gemm.weight
        bias = self.gemm.bias
        return self.gemm_sigmoid_scaling_residualadd.gemm_sigmoid_scaling_residualadd_hip(x, weight, bias, self.scaling_factor)