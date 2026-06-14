import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_min_sum_gelu_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff, sqrtf

// GELU approximation function
__device__ inline float gelu_approx(float x) {
    // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

__global__ void conv_transpose_min_sum_gelu_add_kernel(
    const float* conv_out_ptr, // Input from conv_transpose (N, C, H, W)
    const float* bias_ptr,      // Bias tensor (1, 1, 1)
    float* output_ptr,          // Output tensor (N, 1, 1, W)
    int N, int C, int H, int W) {

    // Each block processes one (N, W) element of the final output.
    // `blockIdx.x` ranges from 0 to N*W - 1.
    int nw_idx = blockIdx.x;

    // Calculate N and W indices for the current output element.
    int n = nw_idx / W;
    int w = nw_idx % W;

    // Shared memory for reduction within the block.
    // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
    extern __shared__ float s_data[];

    // Each thread calculates a partial sum of the minimum values along the H dimension.
    float thread_partial_sum_h = 0.0f;
    for (int h = threadIdx.x; h < H; h += blockDim.x) {
        // Each thread processes one (C, H) slice for the current (N, W) location.
        // Find the minimum value along the channel dimension (C) for the current (N, C, H, W) location.
        float current_min_c = conv_out_ptr[n * C * H * W + 0 * H * W + h * W + w];
        for (int c = 1; c < C; ++c) {
            float val = conv_out_ptr[n * C * H * W + c * H * W + h * W + w];
            if (val < current_min_c) {
                current_min_c = val;
            }
        }
        thread_partial_sum_h += current_min_c;
    }

    // Store the thread's partial sum in shared memory.
    s_data[threadIdx.x] = thread_partial_sum_h;
    __syncthreads();

    // Perform parallel reduction in shared memory.
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Only the first thread in the block writes the final result.
    if (threadIdx.x == 0) {
        // The total sum for the current (N, W) location is now in s_data[0].
        float total_sum_h = s_data[0];

        // Apply GELU activation.
        float gelu_result = gelu_approx(total_sum_h);

        // Add bias. The bias is (1, 1, 1), so it's a single scalar value.
        // PyTorch's broadcasting rules mean we can access it directly as bias_ptr[0].
        float final_result = gelu_result + bias_ptr[0];

        // Store the final result in the output tensor.
        // The output tensor is (N, 1, 1, W), so the index is n * W + w.
        output_ptr[n * W + w] = final_result;
    }
}

torch::Tensor conv_transpose_min_sum_gelu_add_hip(
    torch::Tensor conv_out,
    torch::Tensor bias) {

    // Ensure tensors are on the same device and are contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    conv_out = conv_out.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors.
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int H = conv_out.size(2);
    int W = conv_out.size(3);

    // Output tensor will have shape (N, 1, 1, W) as per the original PyTorch logic.
    auto output = torch::zeros({N, 1, 1, W}, conv_out.options());

    // Each block processes one (N, W) element.
    // So, the number of blocks needed is N * W.
    int num_blocks = N * W;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array.
    // It needs to be block_size * sizeof(float).
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel.
    // The shared memory size is passed as the third argument to the kernel launch.
    conv_transpose_min_sum_gelu_add_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        conv_out.data_ptr<float>(),     // Pointer to conv_transpose output data
        bias.data_ptr<float>(),          // Pointer to bias data
        output.data_ptr<float>(),        // Pointer to output data
        N, C, H, W                       // Dimensions passed to the kernel
    );

    return output;
}
"""

conv_transpose_min_sum_gelu_add = load_inline(
    name="conv_transpose_min_sum_gelu_add",
    cpp_sources=conv_transpose_min_sum_gelu_add_cpp_source,
    functions=["conv_transpose_min_sum_gelu_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.conv_transpose_min_sum_gelu_add = conv_transpose_min_sum_gelu_add

    def forward(self, x):
        x = self.conv_transpose(x)
        # The custom kernel will perform the following operations:
        # 1. torch.min(x, dim=1, keepdim=True)[0]  # Minimum along channel dimension
        # 2. torch.sum(x, dim=2, keepdim=True)     # Sum along height dimension
        # 3. torch.nn.functional.gelu(x)           # GELU activation
        # 4. x = x + self.bias                     # Element-wise addition with bias
        # The output will be (N, 1, 1, W).
        x = self.conv_transpose_min_sum_gelu_add.conv_transpose_min_sum_gelu_add_hip(x, self.bias)
        return x