import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_add_hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Helper function for HardSwish activation
// HardSwish(x) = x * min(max(x + 3, 0), 6) / 6
// This is a common approximation for ReLU6(x) / 6
__device__ inline float hardswish_activation(float x) {
    float y_plus_3 = x + 3.0f;
    // Equivalent to torch.clamp(y_plus_3, 0, 6)
    float relu6_val = fmaxf(0.0f, fminf(6.0f, y_plus_3));
    return x * relu6_val / 6.0f;
}

// Fused kernel for element-wise addition and HardSwish activation.
// This kernel takes the output of a transposed convolution (conv_out) and an
// additional input tensor (add_input), performs:
// 1. y = conv_out + add_input
// 2. result = y * hardswish_activation(y)
// The overall operation simplifies to: result = (conv_out + add_input) * hardswish_activation(conv_out + add_input)
__global__ void fused_add_hardswish_kernel(const float* conv_out_ptr, const float* add_input_ptr, float* output_ptr, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float conv_out_val = conv_out_ptr[idx];
        float add_input_val = add_input_ptr[idx];
        
        // Step 1: y = conv_out + add_input
        float y = conv_out_val + add_input_val;
        
        // Step 2: result = y * hardswish_activation(y)
        float hardswish_y = hardswish_activation(y);
        output_ptr[idx] = y * hardswish_y;
    }
}

// PyTorch wrapper function that launches the fused HIP kernel.
torch::Tensor fused_add_hardswish_hip(torch::Tensor conv_out, torch::Tensor add_input) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    add_input = add_input.contiguous();

    // Get the total number of elements
    auto size = conv_out.numel();

    // Create an output tensor with the same shape and data type as the input
    auto output = torch::zeros_like(conv_out);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_add_hardswish_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // Pointer to conv_transpose output data
        add_input.data_ptr<float>(),    // Pointer to add_input data
        output.data_ptr<float>(),       // Pointer to output data
        size                            // Total number of elements
    );

    return output;
}
"""

fused_add_hardswish = load_inline(
    name="fused_add_hardswish",
    cpp_sources=conv_transpose_add_hardswish_cpp_source,
    functions=["fused_add_hardswish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        # Store a reference to the fused HIP operation
        self.fused_add_hardswish_op = fused_add_hardswish

    def forward(self, x, add_input):
        # Ensure the input tensors are on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()
        if not add_input.is_cuda:
            add_input = add_input.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Call the fused HIP kernel for the remaining operations:
        # 1. y = x + add_input
        # 2. result = y * hardswish_activation(y)
        # This replaces:
        # x = x + add_input
        # x = x * torch.nn.functional.hardswish(x)
        x = self.fused_add_hardswish_op.fused_add_hardswish_hip(x, add_input)
        
        return x