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
#include <cmath> // For expf, fmaxf, fminf

// Fused kernel for Softmax (over channels), Bias Add, Scaling, and Sigmoid (element-wise)
// Input tensor shape: (N, C, H, W)
// Softmax is applied along dimension 1 (channels C)
// Bias tensor shape: (C, 1, 1)
__global__ void fused_softmax_bias_scale_sigmoid_kernel(const float* input, const float* bias, float* output,
                                                        int N, int C, int H, int W, float scaling_factor) {
    // Each thread processes one (H, W) spatial slice for one (N) batch element.
    // This means each thread computes the softmax, bias add, scaling, and sigmoid
    // for all channels C at a specific (n, h, w) location.
    long long total_spatial_elements = (long long)N * H * W;
    long long idx_spatial = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_spatial < total_spatial_elements) {
        // Deconstruct idx_spatial into (n, h, w) coordinates
        long long current_idx_spatial = idx_spatial;
        int n = current_idx_spatial / ((long long)H * W);
        current_idx_spatial %= ((long long)H * W);
        int h = current_idx_spatial / W;
        int w = current_idx_spatial % W;

        // --- Softmax Calculation ---
        // Step 1: Find the maximum value across channels for numerical stability
        float max_val = -INFINITY;
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * H * W) +
                                         c * ((long long)H * W) +
                                         h * W + w;
            max_val = fmaxf(max_val, input[input_linear_idx]);
        }

        // Step 2: Compute the sum of exponentials (denominator for softmax)
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            long long input_linear_idx = n * ((long long)C * H * W) +
                                         c * ((long long)H * W) +
                                         h * W + w;
            sum_exp += expf(input[input_linear_idx] - max_val);
        }

        // Step 3: Compute Softmax, then Bias Add, Scaling, and Sigmoid for each channel
        for (int c = 0; c < C; ++c) {
            long long input_output_linear_idx = n * ((long long)C * H * W) +
                                                c * ((long long)H * W) +
                                                h * W + w;
            
            // Softmax calculation
            float softmax_val = expf(input[input_output_linear_idx] - max_val) / sum_exp;
            
            // Bias Add: x = x_softmax + bias[c]
            float val_after_bias = softmax_val + bias[c];
            
            // Scaling: x = x * scaling_factor
            float val_after_scale = val_after_bias * scaling_factor;
            
            // Sigmoid: x = 1.0f / (1.0f + expf(-x))
            output[input_output_linear_idx] = 1.0f / (1.0f + expf(-val_after_scale));
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_softmax_bias_scale_sigmoid_hip(torch::Tensor input, torch::Tensor bias, float scaling_factor) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor on the same device and with the same data type as input
    auto output = torch::empty_like(input);

    // Calculate kernel launch parameters
    // Each thread processes one (H, W) slice for one N element.
    long long total_spatial_elements = (long long)N * H * W;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_spatial_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_softmax_bias_scale_sigmoid_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        bias.data_ptr<float>(),      // Pointer to bias data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, H, W,                  // Dimensions passed to the kernel
        scaling_factor               // Scaling factor
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
fused_softmax_bias_scale_sigmoid = load_inline(
    name="fused_softmax_bias_scale_sigmoid",
    cpp_sources=hip_kernel_source,
    functions=["fused_softmax_bias_scale_sigmoid_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.scaling_factor = scaling_factor
        # Store a reference to the fused HIP operation
        self.fused_op = fused_softmax_bias_scale_sigmoid

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for Softmax, Bias Add, Scaling, and Sigmoid
        # The bias tensor (C,1,1) is correctly handled by the kernel logic
        # which indexes its data_ptr based on the channel index.
        x = self.fused_op.fused_softmax_bias_scale_sigmoid_hip(x, self.bias, self.scaling_factor)
        
        return x