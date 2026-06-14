import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_batchnorm_scaling_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf

__global__ void gemm_batchnorm_scaling_softmax_kernel(
    const float* input, const float* weight, const float* bias,
    const float* running_mean, const float* running_var, float epsilon,
    const float* scale, float* output, int batch_size, int in_features, int out_features) {
    
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        // Shared memory for reduction (variance calculation)
        extern __shared__ float s_data[];

        // --- GEMM (output = input @ weight.T + bias) ---
        float thread_partial_sum = 0.0f;
        for (int k_idx = threadIdx.x; k_idx < in_features; k_idx += blockDim.x) {
            thread_partial_sum += input[batch_idx * in_features + k_idx] * weight[k_idx * out_features + threadIdx.x];
        }

        float thread_output_val = thread_partial_sum;
        if (bias != nullptr) {
            thread_output_val += bias[threadIdx.x];
        }

        output[batch_idx * out_features + threadIdx.x] = thread_output_val;

        // Synchronize threads before proceeding to batch normalization
        __syncthreads();

        // --- Batch Normalization ---
        // Calculate mean and variance using shared memory for reduction
        float current_val = output[batch_idx * out_features + threadIdx.x];
        float mean_diff = current_val - running_mean[threadIdx.x];

        s_data[threadIdx.x] = mean_diff;
        __syncthreads();

        // Perform parallel reduction for variance calculation
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float variance = s_data[0] / in_features;
        float std_dev_inv = rsqrtf(variance + epsilon);

        // Apply batch normalization
        output[batch_idx * out_features + threadIdx.x] = (current_val - running_mean[threadIdx.x]) * std_dev_inv;

        // Synchronize threads before proceeding to scaling
        __syncthreads();

        // --- Scaling ---
        output[batch_idx * out_features + threadIdx.x] *= scale[0]; // Assuming scale_shape = (1,)
        
        // Synchronize threads before proceeding to Softmax
        __syncthreads();

        // --- Softmax ---
        // Numerically stable Softmax: x = x - max(x)
        float max_val = output[batch_idx * out_features + threadIdx.x];
        for (int col_idx = 1; col_idx < out_features; ++col_idx) {
            max_val = fmaxf(max_val, output[batch_idx * out_features + col_idx]);
        }

        float sum_exp = 0.0f;
        for (int col_idx = 0; col_idx < out_features; ++col_idx) {
            output[batch_idx * out_features + col_idx] -= max_val;
            sum_exp += expf(output[batch_idx * out_features + col_idx]);
        }

        for (int col_idx = 0; col_idx < out_features; ++col_idx) {
            output[batch_idx * out_features + col_idx] = expf(output[batch_idx * out_features + col_idx]) / sum_exp;
        }
    }
}

torch::Tensor gemm_batchnorm_scaling_softmax_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, float epsilon,
    torch::Tensor scale) {
    
    auto batch_size = input.size(0);
    auto in_features = input.size(1);
    auto out_features = weight.size(1);

    auto output = torch::empty({batch_size, out_features}, input.options());

    const int block_size = out_features; // Each block processes one row (batch element) and all columns (out_features)
    const int num_blocks = batch_size;

    size_t shared_mem_bytes = block_size * sizeof(float); // For reduction in batch norm

    hipLaunchKernelGGL(gemm_batchnorm_scaling_softmax_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       input.data_ptr<float>(), weight.data_ptr<float>(), bias.defined() ? bias.data_ptr<float>() : nullptr,
                       running_mean.data_ptr<float>(), running_var.data_ptr<float>(), epsilon,
                       scale.data_ptr<float>(), output.data_ptr<float>(),
                       batch_size, in_features, out_features);

    return output;
}
"""

gemm_batchnorm_scaling_softmax = load_inline(
    name="gemm_batchnorm_scaling_softmax",
    cpp_sources=gemm_batchnorm_scaling_softmax_cpp_source,
    functions=["gemm_batchnorm_scaling_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)) -> None:
        super().__init__()
        self.gemm = nn.Linear(in_features, out_features)
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum)
        self.scale = nn.Parameter(torch.ones(scale_shape))
        self.softmax = nn.Softmax(dim=1)

        # Store the loaded HIP function reference
        self.gemm_batchnorm_scaling_softmax_op = gemm_batchnorm_scaling_softmax

    def forward(self, x):
        # Extract parameters and buffers from nn.Linear and nn.BatchNorm1d
        weight = self.gemm.weight
        bias = self.gemm.bias
        running_mean = self.bn.running_mean
        running_var = self.bn.running_var
        epsilon = self.bn.eps
        scale = self.scale

        # Call the fused HIP kernel
        return self.gemm_batchnorm_scaling_softmax_op.gemm_batchnorm_scaling_softmax_hip(
            x, weight, bias, running_mean, running_var, epsilon, scale
        )