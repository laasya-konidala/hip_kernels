import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_subtract_globalavgpool_logsumexp_gelu_residualadd_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, logf, expf

// GELU approximation using erf
__device__ float gelu_approx(float x) {
    return 0.5f * x * (1.0f + erff(x / sqrtf(2.0f)));
}

__global__ void gemm_subtract_globalavgpool_logsumexp_gelu_residualadd_kernel(
    const float* input, const float* weight, const float* subtract_param, float* output,
    int batch_size, int in_features, int out_features) {
    
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        // Shared memory for reduction (GlobalAvgPool)
        extern __shared__ float s_sum[];

        // --- GEMM ---
        float thread_partial_sum = 0.0f;
        for (int k = 0; k < in_features; ++k) {
            thread_partial_sum += input[batch_idx * in_features + k] * weight[k * out_features + threadIdx.x];
        }

        // --- Subtract ---
        thread_partial_sum -= subtract_param[threadIdx.x];

        // --- GlobalAvgPool ---
        // Store partial sum in shared memory
        s_sum[threadIdx.x] = thread_partial_sum;
        __syncthreads();

        // Perform parallel reduction in shared memory
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Only the first thread in the block writes the final result
        if (threadIdx.x == 0) {
            float global_avg = s_sum[0] / in_features;
            output[batch_idx] = global_avg;
        }
    }
}

__global__ void logsumexp_kernel(const float* input, float* output, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        float val = input[batch_idx];
        // Simple LogSumExp for a single value, which is just the value itself since dim=1 and keepdim=True
        output[batch_idx] = val;
    }
}

__global__ void gelu_kernel(const float* input, float* output, int batch_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        float val = input[batch_idx];
        output[batch_idx] = gelu_approx(val);
    }
}

__global__ void residual_add_kernel(
    const float* input, const float* original_input, float* output,
    int batch_size, int in_features) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * in_features) {
        output[idx] = input[idx / in_features] + original_input[idx];
    }
}

struct GemmSubtractGlobalAvgPoolLogSumExpGeluResidualAddHIP {
    torch::Tensor gemm_weight;
    torch::Tensor subtract_param;
    int out_features;
    int in_features;
    int batch_size;

    GemmSubtractGlobalAvgPoolLogSumExpGeluResidualAddHIP(
        torch::Tensor gemm_weight, torch::Tensor subtract_param, int out_features, int in_features, int batch_size)
        : gemm_weight(gemm_weight), subtract_param(subtract_param), out_features(out_features), in_features(in_features), batch_size(batch_size) {}

    torch::Tensor forward(torch::Tensor input, torch::Tensor original_input) {
        auto output = torch::empty({batch_size, out_features}, input.options());

        const int block_size = out_features;
        const int num_blocks = batch_size;

        hipLaunchKernelGGL(gemm_subtract_globalavgpool_logsumexp_gelu_residualadd_kernel,
                           dim3(num_blocks), dim3(block_size), block_size * sizeof(float), 0,
                           input.data_ptr<float>(), gemm_weight.data_ptr<float>(), subtract_param.data_ptr<float>(), output.data_ptr<float>(),
                           batch_size, in_features, out_features);

        // LogSumExp and GELU are applied element-wise on the already reduced values (which are scalar per batch)
        auto logsumexp_output = torch::empty({batch_size, 1}, input.options());
        hipLaunchKernelGGL(logsumexp_kernel, dim3(batch_size), dim3(1), 0, 0,
                           output.data_ptr<float>(), logsumexp_output.data_ptr<float>(), batch_size);

        auto gelu_output = torch::empty({batch_size, 1}, input.options());
        hipLaunchKernelGGL(gelu_kernel, dim3(batch_size), dim3(1), 0, 0,
                           logsumexp_output.data_ptr<float>(), gelu_output.data_ptr<float>(), batch_size);

        // ResidualAdd needs to be done on the flattened outputs
        auto residual_output = torch::empty({batch_size, in_features}, input.options());
        hipLaunchKernelGGL(residual_add_kernel, dim3((batch_size * in_features + 255) / 256), dim3(256), 0, 0,
                           gelu_output.data_ptr<float>(), original_input.data_ptr<float>(), residual_output.data_ptr<float>(),
                           batch_size, in_features);

        return residual_output;
    }
};
"""

gemm_subtract_globalavgpool_logsumexp_gelu_residualadd = load_inline(
    name="gemm_subtract_globalavgpool_logsumexp_gelu_residualadd",
    cpp_sources=gemm_subtract_globalavgpool_logsumexp_gelu_residualadd_cpp_source,
    functions=["GemmSubtractGlobalAvgPoolLogSumExpGeluResidualAddHIP"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        self.gemm = nn.Linear(in_features, out_features, bias=bias)
        self.subtract = nn.Parameter(torch.randn(out_features))
        self.batch_size = 2048
        self.in_features = in_features
        self.out_features = out_features

        # Initialize the HIP kernel struct
        self.gemm_subtract_globalavgpool_logsumexp_gelu_residualadd_op = \
            gemm_subtract_globalavgpool_logsumexp_gelu_residualadd.GemmSubtractGlobalAvgPoolLogSumExpGeluResidualAddHIP(
                self.gemm.weight, self.subtract, self.out_features, self.in_features, self.batch_size
            )

    def forward(self, x):
        original_x = x.clone().detach()

        # Call the fused HIP kernel
        return self.gemm_subtract_globalavgpool_logsumexp_gelu_residualadd_op.forward(x, original_x)