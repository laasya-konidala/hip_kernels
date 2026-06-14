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

// Fused kernel for element-wise multiplication, InstanceNorm, clamping, and another element-wise multiplication.
// This kernel assumes NCDHW format for input and output tensors.
__global__ void fused_conv3d_mul_instancenorm_clamp_mul_kernel(
    const float* conv_out_ptr, const float* multiplier_ptr, float* out_ptr,
    int N, int C, int D, int H, int W,
    float clamp_min, float clamp_max) {

    // Each thread processes one channel slice for one batch item.
    // This means each thread computes the InstanceNorm and subsequent operations
    // for all spatial elements (D, H, W) of one channel C for one batch item N.
    int nc_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_nc_slices = N * C;

    if (nc_idx < total_nc_slices) {
        int n = nc_idx / C;
        int c = nc_idx % C;

        // Calculate mean and variance for the current channel slice (NCDHW).
        // These are per-channel statistics, not per-spatial-location.
        float sum = 0.0f;
        float sum_sq = 0.0f;
        int total_elements_per_channel_slice = (long long)D * H * W;

        for (long long dhw_idx = 0; dhw_idx < total_elements_per_channel_slice; ++dhw_idx) {
            long long global_idx = n * ((long long)C * D * H * W) +
                                   c * ((long long)D * H * W) +
                                   dhw_idx;
            float val = conv_out_ptr[global_idx];
            sum += val;
            sum_sq += val * val;
        }

        float mean = sum / total_elements_per_channel_slice;
        float var = sum_sq / total_elements_per_channel_slice - mean * mean;
        float std_dev = sqrtf(fmaxf(var, 0.0f)); // Ensure non-negative variance

        // InstanceNorm formula: (x - mean) / sqrt(variance + epsilon)
        // PyTorch's InstanceNorm3d uses a default epsilon of 1e-05.
        const float epsilon = 1e-05f;

        // Second pass: apply InstanceNorm, then other operations.
        for (long long dhw_idx = 0; dhw_idx < total_elements_per_channel_slice; ++dhw_idx) {
            long long global_idx = n * ((long long)C * D * H * W) +
                                   c * ((long long)D * H * W) +
                                   dhw_idx;
            float val = conv_out_ptr[global_idx];

            // 1. Element-wise multiplication by multiplier
            val = val * multiplier_ptr[c];

            // 2. InstanceNorm
            val = (val - mean) / sqrtf(var + epsilon);

            // 3. Clamp
            val = fmaxf(fminf(val, clamp_max), clamp_min);

            // 4. Another element-wise multiplication by multiplier
            val = val * multiplier_ptr[c];

            out_ptr[global_idx] = val;
        }
    }
}

// Fused kernel for max reduction along the channel dimension (dim=1).
// This kernel takes an NCDHW tensor and produces an NDHW tensor by taking the max
// value for each (N, D, H, W) location across the C channels.
__global__ void fused_max_channel_kernel(
    const float* input_ptr, float* output_ptr,
    int N, int C, int D, int H, int W) {

    // Each thread processes one (N, D, H, W) output location.
    int ndhw_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_ndhw_elements = (long long)N * D * H * W;

    if (ndhw_idx < total_ndhw_elements) {
        int n = ndhw_idx / ((long long)D * H * W);
        int d = (ndhw_idx / ((long long)H * W)) % D;
        int h = (ndhw_idx / W) % H;
        int w = ndhw_idx % W;

        float max_val = -INFINITY; // Initialize with a very small number

        // Iterate over the channel dimension for the current (N, D, H, W) location.
        for (int c = 0; c < C; ++c) {
            long long input_global_idx = n * ((long long)C * D * H * W) +
                                         c * ((long long)D * H * W) +
                                         d * ((long long)H * W) +
                                         h * W + w;
            max_val = fmaxf(max_val, input_ptr[input_global_idx]);
        }

        long long output_global_idx = (long long)n * D * H * W + ndhw_idx;
        output_ptr[output_global_idx] = max_val;
    }
}

torch::Tensor fused_conv3d_mul_instancenorm_clamp_mul_max_hip(
    torch::Tensor conv_out, torch::Tensor multiplier,
    float clamp_min, float clamp_max) {

    // Basic checks for tensor properties before kernel launch.
    TORCH_CHECK(conv_out.is_cuda(), "Input tensor 'conv_out' must be on GPU.");
    TORCH_CHECK(multiplier.is_cuda(), "Multiplier tensor must be on GPU.");
    TORCH_CHECK(conv_out.is_floating_point(), "Input tensor 'conv_out' must be a floating-point type.");
    TORCH_CHECK(multiplier.is_floating_point(), "Multiplier tensor must be a floating-point type.");
    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input tensor 'conv_out' must be float32.");
    TORCH_CHECK(multiplier.dtype() == torch::kFloat32, "Multiplier tensor must be float32.");
    TORCH_CHECK(conv_out.dim() == 5, "Input tensor 'conv_out' must be 5-dimensional (N, C, D, H, W).");
    TORCH_CHECK(multiplier.dim() == 4, "Multiplier tensor must be 4-dimensional (C, 1, 1, 1).");
    TORCH_CHECK(conv_out.size(1) == multiplier.size(0), "Channel dimensions must match for input and multiplier.");

    // Get dimensions of the input tensor from the convolution output.
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Create an output tensor of the same shape as the input to the InstanceNorm.
    auto instancenorm_out = torch::empty_like(conv_out);

    // Launch the fused multiplication, InstanceNorm, clamping, and multiplication kernel.
    const int block_size = 256;
    const int total_nc_slices = N * C;
    const int num_blocks_instancenorm = (total_nc_slices + block_size - 1) / block_size;

    hipLaunchKernelGGL(fused_conv3d_mul_instancenorm_clamp_mul_kernel,
                       dim3(num_blocks_instancenorm), dim3(block_size), 0, 0,
                       conv_out.data_ptr<float>(), multiplier.data_ptr<float>(), instancenorm_out.data_ptr<float>(),
                       N, C, D, H, W, clamp_min, clamp_max);

    // Create an output tensor for the final max reduction result.
    // The max reduction is along dimension 1 (channels), so the output shape will be (N, D, H, W).
    auto max_out = torch::empty({N, D, H, W}, conv_out.options());

    // Launch the fused max channel reduction kernel.
    const int total_ndhw_elements = (long long)N * D * H * W;
    const int num_blocks_max = (total_ndhw_elements + block_size - 1) / block_size;

    hipLaunchKernelGGL(fused_max_channel_kernel,
                       dim3(num_blocks_max), dim3(block_size), 0, 0,
                       instancenorm_out.data_ptr<float>(), max_out.data_ptr<float>(),
                       N, C, D, H, W);

    return max_out;
}
"""

fused_ops = load_inline(
    name="conv3d_mul_instancenorm_clamp_mul_max",
    cpp_sources=conv3d_multiply_instance_norm_clamp_multiply_max_cpp_source,
    functions=["fused_conv3d_mul_instancenorm_clamp_mul_max_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape)).cuda()
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv(x)
        return self.fused_ops.fused_conv3d_mul_instancenorm_clamp_mul_max_hip(x, self.multiplier, self.clamp_min, self.clamp_max)