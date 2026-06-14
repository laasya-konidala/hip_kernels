import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_softmax_sigmoid_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, fmaxf

// Fused kernel for Softmax (over channels) followed by Sigmoid (element-wise)
// Input tensor is 5D: (N, C, D, H, W)
// Softmax is applied along dimension 1 (channels C)
__global__ void fused_softmax_sigmoid_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    // Each thread processes one (D, H, W) spatial slice for one batch element N.
    // This means each thread computes the softmax and sigmoid for all channels C
    // at a specific (n, d, h, w) location.
    long long total_spatial_elements = (long long)N * D * H * W;
    long long idx_spatial = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_spatial < total_spatial_elements) {
        // Deconstruct idx_spatial into (n, d, h, w) coordinates
        long long current_idx_spatial = idx_spatial;
        int n = current_idx_spatial / ((long long)D * H * W);
        current_idx_spatial %= ((long long)D * H * W);
        int d = current_idx_spatial / ((long long)H * W);
        current_idx_spatial %= ((long long)H * W);
        int h = current_idx_spatial / W;
        int w = current_idx_spatial % W;

        // --- Softmax Calculation ---
        // Step 1: Find the maximum value across channels for numerical stability
        float max_val = -INFINITY;
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * D * H * W) +
                                         c * ((long long)D * H * W) +
                                         d * ((long long)H * W) +
                                         h * W + w;
            max_val = fmaxf(max_val, input[input_linear_idx]);
        }

        // Step 2: Compute the sum of exponentials (denominator for softmax)
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * D * H * W) +
                                         c * ((long long)D * H * W) +
                                         d * ((long long)H * W) +
                                         h * W + w;
            sum_exp += expf(input[input_linear_idx] - max_val);
        }

        // Step 3: Compute Softmax and then Sigmoid for each channel
        for (int c = 0; c < C; ++c) {
            long long input_output_linear_idx = n * ((long long)C * D * H * W) +
                                                c * ((long long)D * H * W) +
                                                d * ((long long)H * W) +
                                                h * W + w;
            // Softmax calculation
            float softmax_val = expf(input[input_output_linear_idx] - max_val) / sum_exp;
            
            // Step 4: Apply Sigmoid to the softmax output
            output[input_output_linear_idx] = 1.0f / (1.0f + expf(-softmax_val));
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_softmax_sigmoid_hip(torch::Tensor input) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Calculate kernel launch parameters
    // Each thread processes one (D, H, W) slice across all channels for a specific (N, d, h, w) location.
    long long total_spatial_elements = (long long)N * D * H * W;
    const int block_size = 256; // A common and generally efficient block size
    const int num_blocks = (total_spatial_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_softmax_sigmoid_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W                // Dimensions passed to the kernel
    );

    return output;
}
"""

fused_softmax_sigmoid = load_inline(
    name="fused_softmax_sigmoid",
    cpp_sources=conv_transpose_softmax_sigmoid_cpp_source,
    functions=["fused_softmax_sigmoid_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a 3D transposed convolution, then a fused Softmax (over channels) and Sigmoid (element-wise) activation using a custom HIP kernel for improved performance on AMD GPUs."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding, bias=bias).cuda()
        
        # Store the loaded inline extension for fused operations
        self.fused_softmax_sigmoid = fused_softmax_sigmoid

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for Softmax (over channels) and Sigmoid (element-wise)
        x = self.fused_softmax_sigmoid.fused_softmax_sigmoid_hip(x)
        
        return x