import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

group_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void group_norm_kernel(
    const float* x_ptr, float* out_ptr,
    float* gamma_ptr, float* beta_ptr,
    float* running_mean_ptr, float* running_var_ptr,
    int N, int C, int H, int W, int G) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate group index and channel index within the group
        int c_idx = (idx / (H * W)) % C;
        int g_idx = c_idx / (C / G);

        // Calculate the starting channel index for this group
        int group_start_channel = g_idx * (C / G);
        int group_size = C / G;

        // Calculate mean and variance for the current group
        float sum = 0.0f;
        float sum_sq = 0.0f;
        int elements_in_group = 0;

        for (int i = group_start_channel; i < group_start_channel + group_size; ++i) {
            int c_offset = i - group_start_channel;
            int current_idx = idx / (H * W) * C + i * H * W + idx % (H * W);
            sum += x_ptr[current_idx];
            sum_sq += x_ptr[current_idx] * x_ptr[current_idx];
            elements_in_group++;
        }

        float mean_val = sum / elements_in_group;
        float var_val = sum_sq / elements_in_group - mean_val * mean_val;

        // Apply normalization using learned parameters and calculated statistics
        float epsilon = 1e-5f; // Default epsilon for GroupNorm
        for (int i = group_start_channel; i < group_start_channel + group_size; ++i) {
            int c_offset = i - group_start_channel;
            int current_idx = idx / (H * W) * C + i * H * W + idx % (H * W);
            float normalized_val = (x_ptr[current_idx] - mean_val) / sqrtf(var_val + epsilon);
            out_ptr[current_idx] = normalized_val * gamma_ptr[c_offset] + beta_ptr[c_offset];
        }
    }
}

torch::Tensor group_norm_hip(
    torch::Tensor x,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    int num_groups) {

    auto N = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (N * C * H * W + block_size - 1) / block_size;

    group_norm_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        N, C, H, W, num_groups);

    return out;
}
"""

group_norm = load_inline(
    name="group_norm",
    cpp_sources=group_norm_cpp_source,
    functions=["group_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super(ModelNew, self).__init__()
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=num_features)
        self.group_norm_op = group_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract parameters from the nn.GroupNorm layer
        gamma = self.gn.weight
        beta = self.gn.bias
        running_mean = self.gn.running_mean
        running_var = self.gn.running_var
        num_groups = self.gn.num_groups

        # Call the custom HIP kernel
        return self.group_norm_op.group_norm_hip(x, gamma, beta, running_mean, running_var, num_groups)