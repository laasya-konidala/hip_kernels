import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_relu_leakyrelu_gelu_sigmoid_biasadd_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, erff, sqrtf

// Fused kernel for ReLU, LeakyReLU, GELU, Sigmoid, and BiasAdd
__global__ void fused_activations_biasadd_kernel(
    const float* conv_out_ptr, const float* bias_ptr, float* out_ptr,
    int N, int C, int D, int H, int W, float leaky_relu_slope) {

    int total_elements = N * C * D * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        float val = conv_out_ptr[idx];

        // 1. ReLU: max(0, val)
        val = (val > 0) ? val : 0;

        // 2. LeakyReLU: val if val > 0 else val * negative_slope
        val = (val > 0) ? val : val * leaky_relu_slope;

        // 3. GELU (using approximation with erff, matching PyTorch's default 'tanh' approximation if not specified)
        // PyTorch's default GELU is 0.5 * x * (1 + erf(x / sqrt(2)))
        val = 0.5f * val * (1.0f + erff(val * 0.70710678118f)); // 0.70710678118f is 1/sqrt(2)

        // 4. Sigmoid: 1 / (1 + exp(-val))
        val = 1.0f / (1.0f + expf(-val));

        // 5. BiasAdd: val + bias[c]
        int c_idx = (idx / (D * H * W)) % C; // Calculate channel index for bias addition
        val = val + bias_ptr[c_idx];
        
        out_ptr[idx] = val;
    }
}

torch::Tensor fused_activations_biasadd_hip(
    torch::Tensor conv_out, torch::Tensor bias, float leaky_relu_slope) {

    // Ensure tensors are on the same device and are contiguous
    TORCH_CHECK(conv_out.is_cuda(), "Input tensor must be on CUDA (HIP) device.");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on CUDA (HIP) device.");
    TORCH_CHECK(conv_out.is_contiguous(), "Input tensor must be contiguous.");
    TORCH_CHECK(bias.is_contiguous(), "Bias tensor must be contiguous.");

    // Get dimensions from the input tensor
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Output tensor will have the same shape as conv_out
    auto out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int total_elements = N * C * D * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_activations_biasadd_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(), bias.data_ptr<float>(), out.data_ptr<float>(),
        N, C, D, H, W, leaky_relu_slope);

    return out;
}
"""

fused_ops = load_inline(
    name="fused_activations_biasadd",
    cpp_sources=conv3d_relu_leakyrelu_gelu_sigmoid_biasadd_cpp_source,
    functions=["fused_activations_biasadd_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda() 
        self.fused_ops = fused_ops

    def forward(self, x):
        x = self.conv(x)
        # Call the fused kernel for all activation functions and bias addition
        return self.fused_ops.fused_activations_biasadd_hip(x, self.bias, 0.01)