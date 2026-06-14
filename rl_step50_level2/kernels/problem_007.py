import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, erff, sqrtf

// Fused kernel for ReLU, LeakyReLU, GELU, Sigmoid, and Bias Add
// This kernel takes the output of a 3D convolution (N, C, D, H, W),
// a bias tensor (C, 1, 1, 1), applies the activations in sequence,
// and then adds the bias per channel, all in a single pass.
__global__ void fused_activations_bias_kernel(const float* input, const float* bias, float* output, int N, int C, int D, int H, int W, float leaky_relu_slope) {
    int total_elements = N * C * D * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c_idx = (idx / (D * H * W)) % C;
        int c_idx = (idx / (D * H * W)) % C;

        float val = input[idx];

        // 1. ReLU: max(0, val)
        val = (val > 0) ? val : 0;

        // 2. LeakyReLU: val if val > 0 else val * leaky_relu_slope
        val = (val > 0) ? val : val * leaky_relu_slope;

        // 3. GELU (using approximation with erff, matching PyTorch's default 'tanh' approximation if not specified)
        // PyTorch's default GELU is 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        val = 0.5f * val * (1.0f + erff(val * INV_SQRT2_F));

        // 4. Sigmoid: 1 / (1 + exp(-val))
        val = 1.0f / (1.0f + expf(-val));

        // 5. Bias Add: val + bias[c_idx]
        // The bias tensor is (C, 1, 1, 1), so it's indexed only by channel.
        val = val + bias[c_idx];
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_activations_bias_hip(torch::Tensor input, torch::Tensor bias, float leaky_relu_slope) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * D * H * W;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_activations_bias_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        bias.data_ptr<float>(),      // Pointer to bias data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W,               // Dimensions passed to the kernel
        leaky_relu_slope             // Leaky ReLU negative slope
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
fused_ops = load_inline(
    name="fused_activations_bias",
    cpp_sources=hip_kernel_source,
    functions=["fused_activations_bias_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        # Store the negative slope for LeakyReLU (PyTorch's default is 0.01)
        self.leaky_relu_slope = 0.01
        # Store the loaded fused HIP operation
        self.fused_activations_bias_op = fused_ops

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for ReLU, LeakyReLU, GELU, Sigmoid, and Bias Add
        # The bias tensor (C,1,1,1) is correctly handled by the kernel logic
        # which indexes it only by the channel.
        x = self.fused_activations_bias_op.fused_activations_bias_hip(x, self.bias, self.leaky_relu_slope)
        
        return x