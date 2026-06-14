import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_mul_leakyrelu_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, erff

// Fused kernel for element-wise multiplication by a channel-wise multiplier,
// followed by LeakyReLU activation, and then GELU activation.
__global__ void conv_mul_leakyrelu_gelu_kernel(
    const float* conv_out_ptr, // Input from Conv2d (N, C, H, W)
    const float* multiplier_ptr, // Channel-wise multiplier (C, 1, 1)
    float* out_ptr, // Output (N, C, H, W)
    int N, int C, int H, int W,
    float leaky_relu_slope) {

    int total_elements = N * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Calculate NCHW index from flattened index
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (C * H * W);

        float val = conv_out_ptr[idx];

        // Step 1: Element-wise multiplication by channel-specific multiplier
        val = val * multiplier_ptr[c];

        // Step 2: LeakyReLU activation
        val = (val > 0.0f) ? val : val * leaky_relu_slope;

        // Step 3: GELU activation (using approximation with erff, matching PyTorch's default 'tanh' approximation if not specified)
        // PyTorch's default GELU is 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        val = 0.5f * val * (1.0f + erff(val * INV_SQRT2_F));
        
        out_ptr[idx] = val;
    }
}

torch::Tensor conv_mul_leakyrelu_gelu_hip(
    torch::Tensor conv_out,
    torch::Tensor multiplier,
    float leaky_relu_slope) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    multiplier = multiplier.contiguous();

    // Get dimensions from the input tensors
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int H = conv_out.size(2);
    int W = conv_out.size(3);

    // Create an output tensor on the same device and with the same data type as input 'conv_out'
    auto out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int total_elements = N * C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    hipLaunchKernelGGL(conv_mul_leakyrelu_gelu_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       0, // shared_mem_bytes
                       0, // stream
                       conv_out.data_ptr<float>(),
                       multiplier.data_ptr<float>(),
                       out.data_ptr<float>(),
                       N, C, H, W,
                       leaky_relu_slope);

    return out;
}
"""

conv_mul_leakyrelu_gelu = load_inline(
    name="conv_mul_leakyrelu_gelu",
    cpp_sources=conv_mul_leakyrelu_gelu_cpp_source,
    functions=["conv_mul_leakyrelu_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size)
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape))
        self.leaky_relu = nn.LeakyReLU() # This will be used to get the slope for the fused kernel
        self.fused_op = conv_mul_leakyrelu_gelu

    def forward(self, x):
        x = self.conv(x)
        # Extract the slope from the LeakyReLU module
        leaky_relu_slope = self.leaky_relu.negative_slope
        # Call the fused HIP kernel for multiplication, LeakyReLU, and GELU
        return self.fused_op.conv_mul_leakyrelu_gelu_hip(x, self.multiplier, leaky_relu_slope)