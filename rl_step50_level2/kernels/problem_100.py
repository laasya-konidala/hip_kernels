import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_clamp_divide_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Fused kernel for clamp (min_value), and division by a scalar.
// This kernel takes the output of a transposed convolution (N, C, D, H, W),
// clamps each element to a minimum value, and then divides by a scalar divisor.
__global__ void fused_clamp_divide_kernel(const float* input, float* output,
                                           int total_elements, float min_value, float divisor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float val = input[idx];
        
        // Clamp operation: equivalent to torch.clamp(val, min=min_value)
        val = fmaxf(val, min_value);
        
        // Division operation: equivalent to val / divisor
        val = val / divisor;
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused clamp and divide.
torch::Tensor fused_clamp_divide_hip(torch::Tensor input, float min_value, float divisor) {
    // Ensure input is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    input = input.contiguous().cuda();
    
    // Create an empty output tensor on the CUDA device with the same shape and data type as the input.
    auto output = torch::empty_like(input);

    int total_elements = input.numel();
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel.
    fused_clamp_divide_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements,              // Total number of elements to process
        min_value,                   // Scalar min_value for clamping
        divisor                      // Scalar divisor for division
    );

    return output;
}
"""

# Load the inline HIP extension.
fused_clamp_divide = load_inline(
    name="fused_clamp_divide",
    cpp_sources=conv_transpose_clamp_divide_cpp_source,
    functions=["fused_clamp_divide_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed 3D convolution, then a fused
    clamp (min_value) and division by a constant using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the CUDA device.
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        
        # Store scalar parameters to pass to the fused kernel.
        self.min_value = min_value
        self.divisor = divisor
        
        # Store a reference to the fused HIP operation for clamp and divide.
        self.fused_clamp_divide_op = fused_clamp_divide

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation.
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for the remaining operations:
        # x = torch.clamp(x, min=self.min_value)
        # x = x / self.divisor
        x = self.fused_clamp_divide_op.fused_clamp_divide_hip(x, self.min_value, self.divisor)
        
        return x