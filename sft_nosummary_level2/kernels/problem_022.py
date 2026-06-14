import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_scale_residualadd_clamp_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

__global__ void matmul_scale_residualadd_clamp_kernel(
    const float* input, const float* weight, float* output,
    int batch_size, int input_size, int hidden_size,
    float scale_factor, float clamp_min, float clamp_max) {
    
    int batch_idx = blockIdx.y;
    int hidden_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx < batch_size && hidden_idx < hidden_size) {
        float sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            sum += input[batch_idx * input_size + k] * weight[hidden_idx * input_size + k];
        }
        
        sum *= scale_factor;
        sum += sum; // Residual add (sum + sum)
        
        output[batch_idx * hidden_size + hidden_idx] = fmaxf(clamp_min, fminf(sum, clamp_max));
    }
}

torch::Tensor matmul_scale_residualadd_clamp_hip(
    torch::Tensor input, torch::Tensor weight,
    float scale_factor, float clamp_min, float clamp_max) {
    
    auto batch_size = input.size(0);
    auto input_size = input.size(1);
    auto hidden_size = weight.size(0);

    auto output = torch::empty({batch_size, hidden_size}, input.options());

    const int block_size_x = 256; // Threads per block for hidden_size dimension
    const int num_blocks_x = (hidden_size + block_size_x - 1) / block_size_x;
    const int num_blocks_y = batch_size;

    dim3 grid_dim(num_blocks_x, num_blocks_y);
    dim3 block_dim(block_size_x);

    matmul_scale_residualadd_clamp_kernel<<<grid_dim, block_dim>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, input_size, hidden_size, scale_factor, clamp_min, clamp_max
    );

    return output;
}
"""

logsumexp_mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, tanhf

__global__ void logsumexp_mish_kernel(
    const float* input, float* output,
    int batch_size, int hidden_size) {
    
    int batch_idx = blockIdx.x;
    int hidden_idx = blockIdx.y * blockDim.x + threadIdx.x;

    if (batch_idx < batch_size && hidden_idx < hidden_size) {
        float val = input[batch_idx * hidden_size + hidden_idx];
        
        // LogSumExp reduction along dim=1 (hidden_size) with keepdim=True
        // This kernel assumes input is (batch_size, hidden_size) and output is (batch_size, 1)
        // Each thread computes its part of the sum for a specific batch_idx and then reduces.
        // For simplicity, this example uses a basic reduction strategy. For large hidden_size,
        // a more sophisticated reduction (e.g., parallel prefix sum) might be needed for performance.
        
        float sum_exp_val = 0.0f;
        for (int k = 0; k < hidden_size; ++k) {
            sum_exp_val += expf(input[batch_idx * hidden_size + k]);
        }
        
        float logsumexp_result = logf(sum_exp_val);
        
        // Mish activation: x * tanh(softplus(x))
        // softplus(x) = log(1 + exp(x))
        float softplus_logsumexp = logf(1.0f + expf(logsumexp_result));
        float mish_result = logsumexp_result * tanhf(softplus_logsumexp);
        
        output[batch_idx] = mish_result;
    }
}

torch::Tensor logsumexp_mish_hip(torch::Tensor input) {
    auto batch_size = input.size(0);
    auto hidden_size = input.size(1);

    auto output = torch::empty({batch_size, 1}, input.options());

    const int block_size_x = 256; // Threads per block for hidden_size dimension
    const int num_blocks_x = (hidden_size + block_size_x - 1) / block_size_x;
    const int num_blocks_y = batch_size;

    dim3 grid_dim(num_blocks_y, num_blocks_x);
    dim3 block_dim(block_size_x);

    logsumexp_mish_kernel<<<grid_dim, block_dim>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        batch_size, hidden_size
    );

    return output;
}
"""

matmul_scale_residualadd_clamp = load_inline(
    name="matmul_scale_residualadd_clamp",
    cpp_sources=matmul_scale_residualadd_clamp_cpp_source,
    functions=["matmul_scale_residualadd_clamp_hip"],
    verbose=True,
)

logsumexp_mish = load_inline(
    name="logsumexp_mish",
    cpp_sources=logsumexp_mish_cpp_source,
    functions=["logsumexp_mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size)) # nn.Linear's weight is (out_features, in_features)
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        
        self.matmul_scale_residualadd_clamp = matmul_scale_residualadd_clamp
        self.logsumexp_mish = logsumexp_mish

    def forward(self, x):
        # The custom kernel expects (batch_size, input_size) input and (hidden_size, input_size) weight
        # So we need to transpose the weight for correct matmul
        x = self.matmul_scale_residualadd_clamp.matmul_scale_residualadd_clamp_hip(x, self.weight.t(), self.scale_factor, self.clamp_min, self.clamp_max)
        x = self.logsumexp_mish.logsumexp_mish_hip(x)
        return x