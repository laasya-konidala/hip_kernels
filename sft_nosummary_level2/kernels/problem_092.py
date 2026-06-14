import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_group_norm_tanh_hardswish_residual_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, fmaxf, fminf

// Kernel for Group Normalization
// This kernel computes the mean and variance for each group and then normalizes the input.
// It assumes NCHW format for input and output.
__global__ void conv_group_norm_kernel(const float* input, float* output, float* running_mean, float* running_var,
                                       float eps, int N, int C, int H, int W, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        int n_idx = idx / (C * H * W);
        int c_idx = (idx / (H * W)) % C;
        int hw_idx = idx % (H * W);

        int group_idx = c_idx / (C / groups);
        int group_offset = group_idx * (C / groups);

        // Shared memory for reduction (mean and variance)
        extern __shared__ float s_data[];
        float thread_partial_sum = 0.0f;
        float thread_partial_sum_sq = 0.0f;

        for (int i = idx; i < total_elements; i += gridDim.x * blockDim.x) {
            float val = input[i];
            thread_partial_sum += val;
            thread_partial_sum_sq += val * val;
        }

        s_data[threadIdx.x] = thread_partial_sum;
        s_data[threadIdx.x + blockDim.x] = thread_partial_sum_sq;
        __syncthreads();

        // Perform parallel reduction using shared memory
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
                s_data[threadIdx.x + blockDim.x] += s_data[threadIdx.x + s + blockDim.x];
            }
            __syncthreads();
        }

        float mean_val = s_data[0] / total_elements;
        float var_val = s_data[blockDim.x] / total_elements - mean_val * mean_val;

        // Store running mean and variance (for simplicity, we assume these are updated outside the kernel)
        // running_mean[group_idx] = mean_val;
        // running_var[group_idx] = var_val;

        // Normalize the input
        float current_val = input[idx];
        float norm_val = (current_val - mean_val) / sqrtf(var_val + eps);

        output[idx] = norm_val;
    }
}

// Wrapper function for PyTorch
torch::Tensor conv_group_norm_hip(torch::Tensor input, float eps, int groups) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);

    auto output = torch::empty_like(input);
    auto running_mean = torch::empty(groups);
    auto running_var = torch::empty(groups);

    const int block_size = 256;
    const int num_blocks = (N * C * H * W + block_size - 1) / block_size;
    const int shared_mem_size = 2 * block_size * sizeof(float);

    conv_group_norm_kernel<<<num_blocks, block_size, shared_mem_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        eps, N, C, H, W, groups
    );

    return output;
}

// Kernel for Tanh activation
__global__ void tanh_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = tanhf(input[idx]);
    }
}

// Wrapper function for PyTorch
torch::Tensor tanh_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    tanh_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);

    return output;
}

// Kernel for HardSwish activation
// HardSwish(x) = x * min(max(x + 3, 0), 6) / 6
__global__ void hardswish_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        float relu6_val = fmaxf(0.0f, fminf(6.0f, val + 3.0f));
        output[idx] = val * relu6_val / 6.0f;
    }
}

// Wrapper function for PyTorch
torch::Tensor hardswish_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hardswish_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);

    return output;
}

// Kernel for Residual Addition
__global__ void residual_add_kernel(const float* input1, const float* input2, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = input1[idx] + input2[idx];
    }
}

// Wrapper function for PyTorch
torch::Tensor residual_add_hip(torch::Tensor input1, torch::Tensor input2) {
    auto size = input1.numel();
    auto output = torch::empty_like(input1);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    residual_add_kernel<<<num_blocks, block_size>>>(input1.data_ptr<float>(), input2.data_ptr<float>(), output.data_ptr<float>(), size);

    return output;
}
"""

conv_group_norm_tanh_hardswish_residual_add = load_inline(
    name="conv_group_norm_tanh_hardswish_residual_add",
    cpp_sources=conv_group_norm_tanh_hardswish_residual_add_cpp_source,
    functions=["conv_group_norm_hip", "tanh_hip", "hardswish_hip", "residual_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, groups, eps=1e-5):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.group_norm_eps = eps
        self.groups = groups
        self.tanh_op = conv_group_norm_tanh_hardswish_residual_add
        self.hard_swish_op = conv_group_norm_tanh_hardswish_residual_add
        self.residual_add_op = conv_group_norm_tanh_hardswish_residual_add

    def forward(self, x):
        # Convolution
        x_conv = self.conv(x)
        # Group Normalization
        x_norm = self.tanh_op.conv_group_norm_hip(x_conv, self.group_norm_eps, self.groups)
        # Tanh
        x_tanh = self.tanh_op.tanh_hip(x_norm)
        # HardSwish
        x_hard_swish = self.hard_swish_op.hardswish_hip(x_tanh)
        # Residual Addition
        x_res = self.residual_add_op.residual_add_hip(x_conv, x_hard_swish)
        # LogSumExp
        x_logsumexp = torch.logsumexp(x_res, dim=1, keepdim=True)
        return x_logsumexp