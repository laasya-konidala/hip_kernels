import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused LeakyReLU, element-wise addition, and Clamping
fused_leakyrelu_add_clamp_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

// Fused kernel for LeakyReLU, element-wise addition, and Clamping
// This kernel takes the output of a 3D convolution (N, C, D, H, W),
// applies LeakyReLU, adds a channel-wise tensor (C, 1, 1, 1), and then clamps
// the result between a min and max value.
__global__ void fused_leakyrelu_add_clamp_kernel(const float* input, const float* sum_tensor, float* output,
                                                int N, int C, int D, int H, int W,
                                                float negative_slope, float min_val, float max_val) {
    int total_elements = N * C * D * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c_idx = (idx / (D * H * W)) % C;
        int c_idx = (idx / (D * H * W)) % C;

        float val = input[idx];
        
        // 1. LeakyReLU: val if val > 0 else val * negative_slope
        val = (val > 0) ? val : val * negative_slope;
        
        // 2. Element-wise addition by channel-specific sum_tensor
        // The sum_tensor is (C, 1, 1, 1), so it's indexed only by channel.
        val = val + sum_tensor[c_idx];
        
        // 3. Clamp: max(min_val, min(max_val, val))
        val = fmaxf(min_val, fminf(max_val, val));
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_leakyrelu_add_clamp_hip(torch::Tensor input, torch::Tensor sum_tensor,
                                            float negative_slope, float min_val, float max_val) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    sum_tensor = sum_tensor.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an output tensor with the same shape and data type as the input
    auto output = torch::zeros_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * D * H * W;
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_leakyrelu_add_clamp_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        sum_tensor.data_ptr<float>(),// Pointer to sum_tensor data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W,               // Dimensions passed to the kernel
        negative_slope,              // LeakyReLU negative slope
        min_val,                     // Clamp min value
        max_val                      // Clamp max value
    );

    return output;
}
"""

# Load the fused HIP kernel
fused_leakyrelu_add_clamp = load_inline(
    name="fused_leakyrelu_add_clamp",
    cpp_sources=fused_leakyrelu_add_clamp_cpp_source,
    functions=["fused_leakyrelu_add_clamp_hip"],
    verbose=True,
)

# Define the HIP kernel for GELU activation
gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, fmaxf, fminf

// GELU activation function using the approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
__device__ float gelu_activation(float x) {
    // Constant for 1 / sqrt(2)
    const float INV_SQRT2_F = 0.70710678118f;
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Kernel for applying GELU activation element-wise
__global__ void gelu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = gelu_activation(input[idx]);
    }
}

// PyTorch wrapper function that launches the GELU HIP kernel
torch::Tensor gelu_hip(torch::Tensor input) {
    // Ensure the input tensor is on the device and is contiguous
    input = input.contiguous();

    // Get the total number of elements
    int size = input.numel();

    // Create an output tensor with the same shape and data type as the input
    auto output = torch::zeros_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the GELU HIP kernel
    gelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), // Pointer to input data
        output.data_ptr<float>(),// Pointer to output data
        size                     // Total number of elements
    );

    return output;
}
"""

# Load the GELU HIP kernel
gelu = load_inline(
    name="gelu",
    cpp_sources=gelu_cpp_source,
    functions=["gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, then a fused sequence of
    LeakyReLU, element-wise addition, and Clamping activations using a custom HIP kernel,
    followed by GELU activation using another custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, sum_tensor_shape):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the sum_tensor parameter and move it to the GPU
        self.sum_tensor = nn.Parameter(torch.randn(sum_tensor_shape)).cuda()
        # Store constants for the fused kernel
        self.leakyrelu_negative_slope = 0.2
        self.clamp_min_val = -1.0
        self.clamp_max_val = 1.0

        # Store references to the fused HIP operations
        self.fused_leakyrelu_add_clamp_op = fused_leakyrelu_add_clamp
        self.gelu_op = gelu

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for LeakyReLU, element-wise addition, and Clamping
        x = self.fused_leakyrelu_add_clamp_op.fused_leakyrelu_add_clamp_hip(
            x,
            self.sum_tensor,
            self.leakyrelu_negative_slope,
            self.clamp_min_val,
            self.clamp_max_val
        )

        # Call the GELU HIP kernel for the final activation
        x = self.gelu_op.gelu_hip(x)
        
        return x