import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_multiply_instance_norm_clamp_multiply_max_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Fused kernel for element-wise multiplication, Instance Normalization,
// clamping, and another element-wise multiplication.
// This kernel takes the output of a 3D convolution (N, C, D, H, W),
// a multiplier tensor (C, 1, 1, 1), applies the multiplier, normalizes
// each (N, D, H, W) slice across C, clamps the values, applies the multiplier again,
// and then stores the result.
__global__ void fused_multiply_instance_norm_clamp_multiply_kernel(
    const float* input,
    const float* multiplier,
    float* output,
    float* running_mean,
    float* running_var,
    float* save_mean,
    float* save_var,
    float clamp_min,
    float clamp_max,
    int N,
    int C,
    int D,
    int H,
    int W,
    float epsilon,
    int training,
    int track_running_stats) {
    
    // Each thread processes one (N, D, H, W) coordinate.
    long long total_spatial_elements = (long long)N * D * H * W;
    long long idx_spatial = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_spatial < total_spatial_elements) {
        // Deconstruct idx_spatial into (n, d, h, w) coordinates.
        long long current_idx_spatial = idx_spatial;
        int n = current_idx_spatial / ((long long)D * H * W);
        current_idx_spatial %= ((long long)D * H * W);
        int d = current_idx_spatial / ((long long)H * W);
        current_idx_spatial %= ((long long)H * W);
        int h = current_idx_spatial / W;
        int w = current_idx_spatial % W;

        // --- First Multiplication: x = x * multiplier ---
        // This multiplication is applied channel-wise.
        float sum_for_mean[C];
        float sum_for_var[C];
        float val_after_first_mul[C];

        #pragma unroll
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * D * H * W) +
                                         c * ((long long)D * H * W) +
                                         d * ((long long)H * W) +
                                         h * W + w;
            float val = input[input_linear_idx];
            float mul_val = multiplier[c];
            val_after_first_mul[c] = val * mul_val;
            sum_for_mean[c] = val_after_first_mul[c];
            sum_for_var[c] = val_after_first_mul[c] * val_after_first_mul[c];
        }

        // --- Instance Normalization ---
        // Calculate mean and variance for each channel.
        float mean[C];
        float var[C];
        float inv_std[C];

        #pragma unroll
        for (int c = 0; c < C; ++c) {
            mean[c] = sum_for_mean[c] / C;
            var[c] = sum_for_var[c] / C - mean[c] * mean[c];
            var[c] = fmaxf(var[c], 0.0f); // Ensure non-negative variance
            inv_std[c] = rsqrtf(var[c] + epsilon);
        }

        // Update running_mean and running_var if training and track_running_stats are True.
        if (training && track_running_stats) {
            float momentum = 0.1f; // A common default momentum value
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                running_mean[c] = momentum * mean[c] + (1.0f - momentum) * running_mean[c];
                running_var[c] = momentum * var[c] + (1.0f - momentum) * running_var[c];
            }
        }

        // Store mean and var for potential backpropagation (e.g., in InstanceNorm3d).
        if (save_mean != nullptr && save_var != nullptr) {
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                save_mean[c] = mean[c];
                save_var[c] = var[c];
            }
        }

        // --- Normalize and Clamp ---
        // Apply normalization, then clamp, then another multiplication.
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            float normalized_val = (val_after_first_mul[c] - mean[c]) * inv_std[c];
            float clamped_val = fmaxf(fminf(normalized_val, clamp_max), clamp_min);
            float final_val = clamped_val * multiplier[c]; // Second multiplication
            long long output_linear_idx = n * ((long long)C * D * H * W) +
                                         c * ((long long)D * H * W) +
                                         d * ((long long)H * W) +
                                         h * W + w;
            output[output_linear_idx] = final_val;
        }
    }
}

// PyTorch wrapper for the fused kernel.
torch::Tensor fused_multiply_instance_norm_clamp_multiply_hip(
    torch::Tensor input,
    torch::Tensor multiplier,
    float clamp_min,
    float clamp_max,
    float epsilon,
    int training,
    int track_running_stats,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor save_mean,
    torch::Tensor save_var) {
    
    // Basic checks for tensor properties before kernel launch.
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(multiplier.is_cuda(), "Multiplier tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(multiplier.is_floating_point(), "Multiplier tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(multiplier.dtype() == torch::kFloat32, "Multiplier tensor must be float32");
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    TORCH_CHECK(multiplier.dim() == 4, "Multiplier tensor must be 4-dimensional (C, 1, 1, 1)");
    TORCH_CHECK(input.size(1) == multiplier.size(0), "Number of channels in input and multiplier must match");
    TORCH_CHECK(multiplier.size(1) == 1 && multiplier.size(2) == 1 && multiplier.size(3) == 1, "Multiplier spatial dimensions must be 1x1x1 for broadcasting");

    // Get dimensions of the input tensor.
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the GPU with the same shape and data type as the input.
    torch::Tensor output = torch::empty_like(input);

    // Kernel launch parameters.
    // Each thread processes one (N, D, H, W) coordinate.
    long long total_spatial_elements = (long long)N * D * H * W;
    const int block_size = 256;
    const int num_blocks = (total_spatial_elements + block_size - 1) / block_size;

    // Launch the HIP kernel.
    fused_multiply_instance_norm_clamp_multiply_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        multiplier.data_ptr<float>(),
        output.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        save_mean.data_ptr<float>(),
        save_var.data_ptr<float>(),
        clamp_min,
        clamp_max,
        N, C, D, H, W,
        epsilon,
        training,
        track_running_stats
    );

    return output;
}
"""

fused_ops = load_inline(
    name="conv3d_multiply_instance_norm_clamp_multiply_max",
    cpp_sources=conv3d_multiply_instance_norm_clamp_multiply_max_cpp_source,
    functions=["fused_multiply_instance_norm_clamp_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """A 3D convolutional layer followed by a fused sequence of
    multiplication, instance normalization, clamping, multiplication,
    and a max operation, all implemented in a custom HIP kernel
    for improved performance on AMD GPUs."""
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU.
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the multiplier parameter and move it to the GPU.
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape)).cuda()
        # Store the clamp values.
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        # Store a reference to the fused HIP operation.
        self.fused_op = fused_ops.fused_multiply_instance_norm_clamp_multiply_hip
        # Initialize running_mean and running_var for InstanceNorm3d.
        # These are typically (C,) tensors, but for the fused kernel,
        # we pass pointers to float arrays of size C.
        self.running_mean = torch.zeros(out_channels).cuda()
        self.running_var = torch.ones(out_channels).cuda()
        # Initialize save_mean and save_var for potential backpropagation.
        # These are also (C,) tensors.
        self.save_mean = torch.zeros(out_channels).cuda()
        self.save_var = torch.zeros(out_channels).cuda()
        # InstanceNorm3d's epsilon (default is 1e-5)
        self.instance_norm_epsilon = 1e-5
        # Flags for InstanceNorm3d (training and track_running_stats)
        # These are typically determined by the model's training mode,
        # but for the fused kernel, we pass integer values (0 for False, 1 for True).
        self.training_flag = 1 # Assume training mode for the fused kernel
        self.track_running_stats_flag = 1 # Assume track_running_stats is True

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation.
        x = self.conv(x)

        # Call the fused HIP kernel for the sequence:
        # x = x * multiplier
        # x = instance_norm(x)
        # x = torch.clamp(x, self.clamp_min, self.clamp_max)
        # x = x * multiplier
        # The kernel internally handles the channel-wise operations
        # and the max operation (dim=1) is performed by PyTorch after the kernel.
        x = self.fused_op(
            x,
            self.multiplier,
            self.clamp_min,
            self.clamp_max,
            self.instance_norm_epsilon,
            self.training_flag,
            self.track_running_stats_flag,
            self.running_mean,
            self.running_var,
            self.save_mean,
            self.save_var
        )

        # The fused kernel performs the operations along dimension 1 (channels),
        # so the subsequent torch.max(x, dim=1)[0] is effectively a no-op
        # if the kernel's output is already correctly processed.
        # We keep it here to match the original model's output shape expectation
        # (removing the channel dimension).
        x = torch.max(x, dim=1)[0]
        
        return x