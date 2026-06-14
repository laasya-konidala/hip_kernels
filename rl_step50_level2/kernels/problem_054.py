import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_mul_leakyrelu_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff, sqrtf, fmaxf, fminf

// Fused kernel for element-wise multiplication by a channel-wise multiplier,
// followed by LeakyReLU activation, and then GELU activation.
// Input tensor shape: (N, C, H, W)
// Multiplier tensor shape: (C, 1, 1)
__global__ void fused_mul_leakyrelu_gelu_kernel(const float* input, const float* multiplier, float* output,
                                                int N, int C, int H, int W, float leaky_relu_slope) {
    int total_elements = N * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H*W)) % C;
        int c_idx = (idx / (H * W)) % C;

        float val = input[idx];
        
        // 1. Element-wise multiplication by channel-specific multiplier
        // The multiplier is (C, 1, 1), so it's indexed only by channel.
        val = val * multiplier[c_idx];
        
        // 2. LeakyReLU: val if val > 0 else val * leaky_relu_slope
        val = (val > 0) ? val : val * leaky_relu_slope;
        
        // 3. GELU (using approximation with erff, matching PyTorch's default 'tanh' approximation if not specified)
        // PyTorch's default GELU is 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        val = 0.5f * val * (1.0f + erff(val * INV_SQRT2_F));
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_mul_leakyrelu_gelu_hip(torch::Tensor input, torch::Tensor multiplier, float leaky_relu_slope) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(multiplier.is_cuda(), "Multiplier tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(multiplier.is_floating_point(), "Multiplier tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(multiplier.dtype() == torch::kFloat32, "Multiplier tensor must be float32");

    // Ensure input tensor is 4D (N, C, H, W)
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");
    // Ensure multiplier tensor is 3D (C, 1, 1) and its channel dimension matches input's channel dimension
    TORCH_CHECK(multiplier.dim() == 3, "Multiplier tensor must be 3-dimensional (C, 1, 1)");
    TORCH_CHECK(multiplier.size(0) == input.size(1), "Multiplier channels must match input channels");
    TORCH_CHECK(multiplier.size(1) == 1 && multiplier.size(2) == 1, "Multiplier spatial dimensions must be 1x1 for broadcasting");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (total_elements + block_size - 1) / block_size; // Ceiling division

    // Launch the HIP kernel
    fused_mul_leakyrelu_gelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        multiplier.data_ptr<float>(),// Pointer to multiplier data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, H, W,                  // Dimensions passed to the kernel
        leaky_relu_slope              // Leaky ReLU negative slope
    );

    return output;
}
"""

# Load the HIP kernel and its Python wrapper function
fused_mul_leakyrelu_gelu = load_inline(
    name="fused_mul_leakyrelu_gelu",
    cpp_sources=conv_mul_leakyrelu_gelu_cpp_source,
    functions=["fused_mul_leakyrelu_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused sequence of
    multiplication by a learnable scalar, LeakyReLU, and GELU activations
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, multiplier_shape):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the multiplier parameter and move it to the GPU
        self.multiplier = nn.Parameter(torch.randn(multiplier_shape)).cuda()
        # Store the leaky ReLU negative slope (default is 0.01)
        self.leaky_relu_slope = 0.01 
        
        # Store a reference to the fused HIP operation
        self.fused_mul_leakyrelu_gelu_op = fused_mul_leakyrelu_gelu

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for multiplication, LeakyReLU, and GELU
        # The multiplier tensor (C,1,1) is correctly handled by the kernel logic
        # which indexes its data_ptr based on the channel index.
        x = self.fused_mul_leakyrelu_gelu_op.fused_mul_leakyrelu_gelu_hip(x, self.multiplier, self.leaky_relu_slope)
        
        return x