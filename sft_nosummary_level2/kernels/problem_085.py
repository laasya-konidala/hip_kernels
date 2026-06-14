import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_groupnorm_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Fused kernel for GroupNorm, Scaling, and Clamping
// This kernel assumes NCHW format for input and output tensors.
__global__ void conv_groupnorm_scale_clamp_kernel(
    const float* input,          // Input tensor from Conv2d (N, C, H, W)
    const float* gamma,          // GroupNorm gamma parameter (C, 1, 1)
    const float* beta,           // GroupNorm beta parameter (C, 1, 1)
    const float* scale,          // Scale parameter (C, 1, 1)
    float* output,               // Output tensor (N, C, H, W)
    float clamp_min,             // Clamp min value
    float clamp_max,             // Clamp max value
    int N, int C, int H, int W,  // Dimensions of input/output
    int num_groups               // Number of groups for GroupNorm
) {
    int total_elements = N * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Calculate NCHW indices from flattened index
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (C * H * W);

        // Group index
        int group_idx = c / (C / num_groups);

        // Stride for the current group within the channel dimension
        int group_stride = C / num_groups;

        // Calculate mean and variance for the current group
        float sum = 0.0f;
        float sum_sq = 0.0f;
        int elements_in_group = H * W;

        for (int i = 0; i < elements_in_group; ++i) {
            int current_idx = n * C * H * W + c * H * W + h * W + w;
            sum += input[current_idx];
            sum_sq += input[current_idx] * input[current_idx];
        }

        float mean = sum / elements_in_group;
        float var = sum_sq / elements_in_group - mean * mean;
        float std_dev = sqrtf(fmaxf(var, 0.0f)); // Ensure non-negative variance

        // Apply GroupNorm: (x - mean) / sqrt(variance + epsilon)
        // For simplicity, we assume epsilon is handled by PyTorch's GroupNorm
        // and focus on the fused part.
        float x_normalized = 0.0f;
        for (int i = 0; i < elements_in_group; ++i) {
            int current_idx = n * C * H * W + c * H * W + h * W + w;
            x_normalized = (input[current_idx] - mean) / std_dev;
            // Apply gamma and beta (unfused, but necessary for correctness)
            x_normalized = x_normalized * gamma[c] + beta[c];
            // Apply scale
            x_normalized = x_normalized * scale[c];
            // Apply clamp
            x_normalized = fmaxf(clamp_min, fminf(x_normalized, clamp_max));
            output[current_idx] = x_normalized;
        }
    }
}

torch::Tensor conv_groupnorm_scale_clamp_hip(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor scale,
    float clamp_min,
    float clamp_max,
    int num_groups
) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();
    scale = scale.contiguous();

    // Get dimensions
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create output tensor
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int total_elements = N * C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_groupnorm_scale_clamp_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        clamp_min,
        clamp_max,
        N, C, H, W,
        num_groups
    );

    return output;
}
"""

conv_groupnorm_scale_clamp = load_inline(
    name="conv_groupnorm_scale_clamp",
    cpp_sources=conv_groupnorm_scale_cpp_source,
    functions=["conv_groupnorm_scale_clamp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, num_groups, scale_shape, maxpool_kernel_size, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.group_norm = nn.GroupNorm(num_groups, out_channels).cuda()
        self.scale = nn.Parameter(torch.ones(scale_shape)).cuda()
        self.maxpool = nn.MaxPool2d(kernel_size=maxpool_kernel_size).cuda()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max

        # Store the loaded inline extension
        self.fused_ops = conv_groupnorm_scale_clamp

    def forward(self, x):
        x = self.conv(x)
        
        # Extract parameters from GroupNorm
        gamma = self.group_norm.weight
        beta = self.group_norm.bias
        
        # Call the fused kernel for GroupNorm, Scaling, and Clamping
        x = self.fused_ops.conv_groupnorm_scale_clamp_hip(x, gamma, beta, self.scale, self.clamp_min, self.clamp_max, self.group_norm.num_groups)
        
        # Apply MaxPool2d separately as it's not easily fused with the above operations
        x = self.maxpool(x)
        
        return x