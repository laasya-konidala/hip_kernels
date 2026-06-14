import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

bmm_instance_norm_sum_residual_add_multiply_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void fused_bmm_instance_norm_sum_residual_add_multiply_kernel(
    const float* x_in, const float* y_in, float* out,
    float* gamma, float* beta, float eps, int batch_size, int in_features, int out_features) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * out_features) {
        int b = idx / out_features;
        int f = idx % out_features;

        // Step 1: BMM (x_in @ gamma)
        float x_val = 0.0f;
        for (int k = 0; k < in_features; ++k) {
            x_val += x_in[b * in_features + k] * gamma[f * in_features + k];
        }

        // Step 2: InstanceNorm (x_val)
        // Calculate mean and variance for the current feature across the batch
        float sum_mean = 0.0f;
        float sum_var = 0.0f;
        for (int i = 0; i < batch_size; ++i) {
            float val = x_in[i * in_features + f];
            sum_mean += val;
            sum_var += val * val;
        }
        float mean = sum_mean / batch_size;
        float var = sum_var / batch_size - mean * mean;

        float normed_x_val = (x_val - mean) / sqrtf(var + eps);

        // Step 3: Sum (normed_x_val + y_in[b, f])
        float sum_val = normed_x_val + y_in[b * out_features + f];

        // Step 4: Residual Add (sum_val + y_in[b, f])
        float residual_add_val = sum_val + y_in[b * out_features + f];

        // Step 5: Multiply (residual_add_val * y_in[b, f])
        out[b * out_features + f] = residual_add_val * y_in[b * out_features + f];
    }
}

torch::Tensor fused_bmm_instance_norm_sum_residual_add_multiply_hip(
    torch::Tensor x_in, torch::Tensor y_in, torch::Tensor gamma, torch::Tensor beta, float eps) {
    
    auto batch_size = x_in.size(0);
    auto in_features = x_in.size(1);
    auto out_features = y_in.size(1);

    auto out = torch::empty({batch_size, out_features}, x_in.options());

    const int block_size = 256;
    const int num_blocks = (batch_size * out_features + block_size - 1) / block_size;

    fused_bmm_instance_norm_sum_residual_add_multiply_kernel<<<num_blocks, block_size>>>(
        x_in.data_ptr<float>(), y_in.data_ptr<float>(), out.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(), eps, batch_size, in_features, out_features);

    return out;
}
"""

fused_ops = load_inline(
    name="fused_bmm_instance_norm_sum_residual_add_multiply",
    cpp_sources=bmm_instance_norm_sum_residual_add_multiply_cpp_source,
    functions=["fused_bmm_instance_norm_sum_residual_add_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.bmm = nn.Linear(in_features, out_features)
        self.instance_norm = nn.InstanceNorm2d(out_features, eps=eps, momentum=momentum)
        self.fused_ops = fused_ops

    def forward(self, x, y):
        x = self.bmm(x)
        x = self.instance_norm(x.unsqueeze(1).unsqueeze(1)).squeeze(1).squeeze(1)
        
        # Extract gamma and beta from instance_norm
        gamma = self.instance_norm.weight
        beta = self.instance_norm.bias
        
        return self.fused_ops.fused_bmm_instance_norm_sum_residual_add_multiply_hip(x, y, gamma, beta, self.instance_norm.eps)