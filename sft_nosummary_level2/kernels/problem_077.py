import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_scale_batch_norm_global_avg_pool_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for element-wise scaling, batch normalization, and global average pooling.
// This kernel takes the output of a transposed convolution (N, C, D, H, W),
// scales it by a constant factor, normalizes it using pre-computed batch norm parameters,
// and then computes the mean across D, H, W dimensions for each N, C pair.
__global__ void fused_scale_bn_global_avg_pool_kernel(
    const float* conv_out_ptr,          // Input from ConvTranspose3d (N, C, D, H, W)
    float* bn_out_ptr,                  // Output after BatchNorm (N, C, 1, 1, 1)
    float* running_mean_ptr,            // Running mean for BatchNorm (C)
    float* running_var_ptr,             // Running variance for BatchNorm (C)
    float* weight_ptr,                  // Weight for BatchNorm (C)
    float* bias_ptr,                    // Bias for BatchNorm (C)
    float scale_factor,                 // Scalar to multiply by
    int N, int C, int D, int H, int W) {

    // Each thread processes one (N, C) slice for reduction.
    // The grid is launched with N*C blocks, each block has 1 thread.
    int nc_idx = blockIdx.x; // Global index for N*C pairs

    if (nc_idx < N * C) {
        int n = nc_idx / C;
        int c = nc_idx % C;

        // Shared memory for reduction within the block.
        // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
        extern __shared__ float s_sum[]; 

        float thread_partial_sum = 0.0f;
        float thread_partial_sum_sq = 0.0f;
        int total_elements_in_slice = D * H * W;

        // Calculate the base offset for the current (n, c) slice in the input tensor.
        // The input tensor is assumed to be stored in NCDHW format.
        long long base_offset = (long long)n * C * D * H * W + (long long)c * D * H * W;

        // Loop through elements in the current (N, C) slice.
        for (int i = threadIdx.x; i < total_elements_in_slice; i += blockDim.x) {
            float val = conv_out_ptr[base_offset + i];
            
            // Apply scale_factor
            val *= scale_factor;

            thread_partial_sum += val;
            thread_partial_sum_sq += val * val;
        }

        s_sum[threadIdx.x] = thread_partial_sum;
        s_sum[threadIdx.x + blockDim.x] = thread_partial_sum_sq; // Store squared sum in an offset array
        __syncthreads();

        // Perform parallel reduction in shared memory.
        // This loop assumes blockDim.x is a power of 2 for optimal performance.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
                s_sum[threadIdx.x + blockDim.x] += s_sum[threadIdx.x + s + blockDim.x]; // Accumulate squared sums
            }
            __syncthreads();
        }

        // Only the first thread (threadIdx.x == 0) writes the final result.
        if (threadIdx.x == 0) {
            float total_sum = s_sum[0];
            float total_sum_sq = s_sum[blockDim.x]; // Retrieve accumulated squared sum

            float mean_val = total_sum / total_elements_in_slice;
            float var_val = total_sum_sq / total_elements_in_slice - mean_val * mean_val;

            // Update running statistics (assuming momentum=1 for simplicity, as it's common in inference)
            // These are typically updated during training, not inference.
            // For inference, these are loaded from saved state.
            running_mean_ptr[c] = mean_val;
            running_var_ptr[c] = var_val;

            // BatchNorm formula: (x - mean) / sqrt(variance + epsilon)
            // Since we're doing global avg pool, the mean_val and var_val are per-channel.
            // The output tensor bn_out_ptr is (N, C, 1, 1, 1).
            float epsilon = 1e-5f; // Hardcoded epsilon, can be passed if needed
            float inv_std = rsqrtf(var_val + epsilon);

            // Calculate the channel-wise output for global avg pool.
            // The output for each (n, c) is the same scalar value.
            float final_output_val = (mean_val - running_mean_ptr[c]) * inv_std * weight_ptr[c] + bias_ptr[c];
            bn_out_ptr[(long long)n * C + c] = final_output_val;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_scale_bn_global_avg_pool_hip(
    torch::Tensor conv_out,              // Output from ConvTranspose3d (N, C, D, H, W)
    torch::Tensor running_mean,          // Running mean for BatchNorm (C)
    torch::Tensor running_var,           // Running variance for BatchNorm (C)
    torch::Tensor weight,                // Weight for BatchNorm (C)
    torch::Tensor bias,                  // Bias for BatchNorm (C)
    float scale_factor) {                // Scalar to multiply by

    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(conv_out.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(running_mean.is_cuda(), "Running mean must be on GPU");
    TORCH_CHECK(running_var.is_cuda(), "Running variance must be on GPU");
    TORCH_CHECK(weight.is_cuda(), "Weight must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias must be on GPU");

    TORCH_CHECK(conv_out.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(running_mean.is_floating_point(), "Running mean must be a floating-point type");
    TORCH_CHECK(running_var.is_floating_point(), "Running variance must be a floating-point type");
    TORCH_CHECK(weight.is_floating_point(), "Weight must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias must be a floating-point type");

    TORCH_CHECK(conv_out.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(running_mean.dtype() == torch::kFloat32, "Running mean must be float32");
    TORCH_CHECK(running_var.dtype() == torch::kFloat32, "Running variance must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias must be float32");

    TORCH_CHECK(conv_out.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    TORCH_CHECK(running_mean.dim() == 1, "Running mean must be 1-dimensional (C)");
    TORCH_CHECK(running_var.dim() == 1, "Running variance must be 1-dimensional (C)");
    TORCH_CHECK(weight.dim() == 1, "Weight must be 1-dimensional (C)");
    TORCH_CHECK(bias.dim() == 1, "Bias must be 1-dimensional (C)");

    TORCH_CHECK(conv_out.size(1) == running_mean.size(0), "Channel mismatch between input and running_mean");
    TORCH_CHECK(conv_out.size(1) == running_var.size(0), "Channel mismatch between input and running_var");
    TORCH_CHECK(conv_out.size(1) == weight.size(0), "Channel mismatch between input and weight");
    TORCH_CHECK(conv_out.size(1) == bias.size(0), "Channel mismatch between input and bias");

    // Get dimensions of the input tensor from ConvTranspose3d
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Output tensor for BatchNorm results, shape (N, C, 1, 1, 1)
    auto bn_out = torch::empty({N, C, 1, 1, 1}, conv_out.options());

    // Launch the HIP kernel
    // Each block processes one (N, C) pair.
    // So, we need N*C blocks, each with 1 thread.
    const int num_nc_pairs = N * C;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = num_nc_pairs;

    // Calculate shared memory size required for the kernel.
    // We need 2 * block_size floats for s_sum and s_sum_sq.
    const int shared_mem_bytes = 2 * block_size * sizeof(float);

    hipLaunchKernelGGL(fused_scale_bn_global_avg_pool_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       conv_out.data_ptr<float>(),
                       bn_out.data_ptr<float>(),
                       running_mean.data_ptr<float>(),
                       running_var.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       bias.data_ptr<float>(),
                       scale_factor,
                       N, C, D, H, W);

    return bn_out;
}
"""

fused_ops = load_inline(
    name="fused_scale_bn_global_avg_pool",
    cpp_sources=conv_transpose_scale_batch_norm_global_avg_pool_cpp_source,
    functions=["fused_scale_bn_global_avg_pool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a 3D transposed convolution, then a fused
    element-wise scaling, batch normalization, and global average pooling
    using a custom HIP kernel for improved performance on AMD GPUs."""
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size).cuda()
        
        # Initialize BatchNorm3d and move its parameters to the GPU
        self.batch_norm = nn.BatchNorm3d(out_channels, eps=eps, momentum=momentum).cuda()
        
        # Store the scale_factor
        self.scale_factor = scale_factor
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_ops.fused_scale_bn_global_avg_pool_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for scaling, batch normalization, and global average pooling.
        # The running_mean, running_var, weight, and bias are parameters of BatchNorm3d.
        # They are expected to be on the GPU and correctly sized.
        return self.fused_op(
            x,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.scale_factor
        )