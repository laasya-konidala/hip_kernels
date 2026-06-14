import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_add_min_gelu_multiply_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff, fminf

// GELU approximation function
__device__ inline float gelu_approx(float x) {
    // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

__global__ void conv_transpose_add_min_gelu_multiply_kernel(
    const float* input,
    float* output,
    int N, int C, int H, int W,
    float add_value,
    float multiply_value
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate the flattened index for NCHW tensor
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // We need to extract n, c, h, w from idx
        int w = idx % W;
        int temp = idx / W;
        int h = temp % H;
        temp = temp / H;
        int c = temp % C;
        int n = temp / C;

        float val = input[idx];

        // 1. Add a value
        val = val + add_value;

        // 2. Take the minimum with 0.0
        val = fminf(val, 0.0f);

        // 3. Apply GELU approximation
        val = gelu_approx(val);

        // 4. Multiply by a value
        val = val * multiply_value;

        output[idx] = val;
    }
}

torch::Tensor conv_transpose_add_min_gelu_multiply_hip(
    torch::Tensor input,
    float add_value,
    float multiply_value
) {
    // Ensure input is on CUDA
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an output tensor with the same shape and type as input
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int total_elements = N * C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_transpose_add_min_gelu_multiply_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        add_value,
        multiply_value
    );

    return output;
}
"""

conv_transpose_add_min_gelu_multiply = load_inline(
    name="conv_transpose_add_min_gelu_multiply",
    cpp_sources=conv_transpose_add_min_gelu_multiply_cpp_source,
    functions=["conv_transpose_add_min_gelu_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a transposed convolution, then a fused
    element-wise add, min with zero, GELU, and multiply by a value
    using a custom HIP kernel for improved performance on AMD GPUs."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, add_value, multiply_value):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride)
        self.add_value = add_value
        self.multiply_value = multiply_value
        self.fused_kernel = conv_transpose_add_min_gelu_multiply

    def forward(self, x):
        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Call the fused HIP kernel for the remaining operations:
        # x = x + self.add_value
        # x = torch.min(x, torch.tensor(0.0, device=x.device))
        # x = torch.nn.functional.gelu(x)
        # x = x * self.multiply_value
        x = self.fused_kernel.conv_transpose_add_min_gelu_multiply_hip(x, self.add_value, self.multiply_value)
        
        return x