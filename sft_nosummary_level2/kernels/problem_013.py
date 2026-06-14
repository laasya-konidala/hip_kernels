import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_mean_add_softmax_tanh_scaling_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf
#include <cfloat> // For FLT_MAX

__global__ void conv_transpose_mean_add_softmax_tanh_scaling_kernel(
    const float* conv_out_ptr, const float* bias_ptr, float* out_ptr,
    int B, int C, int D, int H, int W, float scaling_factor) {

    // Each thread processes one (B, C, H, W) output element
    int total_output_elements = B * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_output_elements) {
        
        // Decompose idx into B, C, H, W coordinates
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int b = idx / (C * H * W);

        // 1. Calculate mean over D dimension for conv_out (output of ConvTranspose3d)
        //    This is equivalent to summing over D and then dividing by D.
        float sum_d = 0.0f;
        for (int d = 0; d < D; ++d) {
            // conv_out_ptr has shape (B, C, D, H, W)
            int conv_out_idx = b * (C * D * H * W) + c * (D * H * W) + d * (H * W) + h * W + w;
            sum_d += conv_out_ptr[conv_out_idx];
        }
        float mean_val = sum_d / D;

        // 2. Add bias (broadcasted over D)
        //    bias_ptr has shape (1, C, 1, 1, 1)
        float val_after_bias = mean_val + bias_ptr[c];

        // 3. Softmax (across channels)
        //    This is a bit tricky because we need to calculate the max for numerical stability.
        //    We'll do a reduction to find the max for the current (b, h, w) slice, then use it for softmax.
        //    This requires shared memory for reduction.
        extern __shared__ float s_data[];

        // First pass: find max for numerical stability
        float thread_max_val = -FLT_MAX;
        for (int c_softmax = 0; c_softmax < C; ++c_softmax) {
            // Calculate the value that would be used in softmax
            float current_val = mean_val + bias_ptr[c_softmax]; // Equivalent to val_after_bias for this c_softmax
            thread_max_val = fmaxf(thread_max_val, current_val);
        }

        s_data[threadIdx.x] = thread_max_val;
        __syncthreads();

        // Perform parallel reduction to find the maximum for the block
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
            }
            __syncthreads();
        }

        float max_val_for_softmax = s_data[0]; // The maximum value for the current (b, h, w) slice

        // Second pass: calculate softmax using the found max_val_for_softmax
        float sum_exp = 0.0f;
        float current_exp_val = 0.0f;
        for (int c_softmax = 0; c_softmax < C; ++c_softmax) {
            current_val = mean_val + bias_ptr[c_softmax]; // Equivalent to val_after_bias for this c_softmax
            current_exp_val = expf(current_val - max_val_for_softmax);
            sum_exp += current_exp_val;

            // Store the intermediate exp_val for later use in tanh and scaling
            // We'll use the same indexing scheme as the output
            int out_idx = b * (C * H * W) + c_softmax * (H * W) + h * W + w;
            s_data[out_idx - b * (C * H * W)] = current_exp_val; // Store in shared memory for current block
        }
        __syncthreads();

        // Final softmax calculation and subsequent tanh and scaling
        float final_softmax_val = current_exp_val / sum_exp;
        float final_val_before_tanh = final_softmax_val;

        // 4. Tanh activation
        float tanh_val = tanhf(final_val_before_tanh);

        // 5. Scaling
        float final_output_val = tanh_val * scaling_factor;

        // Write the final output
        int out_idx = b * (C * H * W) + c * (H * W) + h * W + w;
        out_ptr[out_idx] = final_output_val;
    }
}

torch::Tensor conv_transpose_mean_add_softmax_tanh_scaling_hip(
    torch::Tensor conv_out, torch::Tensor bias, float scaling_factor) {

    // Ensure inputs are on the same device and are contiguous
    // Contiguous memory layout simplifies indexing in the kernel
    conv_out = conv_out.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    int B = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Output tensor will have the same B, C, H, W as conv_out.mean(dim=2, keepdim=True)
    auto out = torch::empty({B, C, 1, H, W}, conv_out.options());

    const int total_output_elements = B * C * H * W;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Shared memory size for reduction (C elements for max reduction, C*H*W for exp storage)
    // We need enough space for the maximum of these two.
    // For softmax, we need C*H*W elements for storing intermediate exp values.
    const int shared_mem_size = C * H * W * sizeof(float);

    hipLaunchKernelGGL(conv_transpose_mean_add_softmax_tanh_scaling_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_size, 0,
                       conv_out.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
                       B, C, D, H, W, scaling_factor);

    return out;
}
"""

conv_transpose_mean_add_softmax_tanh_scaling = load_inline(
    name="conv_transpose_mean_add_softmax_tanh_scaling",
    cpp_sources=conv_transpose_mean_add_softmax_tanh_scaling_cpp_source,
    functions=["conv_transpose_mean_add_softmax_tanh_scaling_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.bias = nn.Parameter(torch.randn(1, out_channels, 1, 1, 1))  # Broadcastable bias over channels
        self.scaling_factor = scaling_factor
        self.custom_op = conv_transpose_mean_add_softmax_tanh_scaling

    def forward(self, x):
        # Perform the transposed convolution first
        x = self.conv_transpose(x)  # (B, C, D, H, W)

        # Call the fused HIP kernel for mean, bias addition, softmax, tanh, and scaling
        # Note: The kernel expects the output of conv_transpose directly and handles mean pooling internally.
        # The bias tensor is passed separately.
        return self.custom_op.conv_transpose_mean_add_softmax_tanh_scaling_hip(x, self.bias, self.scaling_factor)