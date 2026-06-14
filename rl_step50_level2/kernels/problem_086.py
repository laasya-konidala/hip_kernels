import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_divide_gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, sqrtf

// Fused kernel for element-wise division by a scalar and GELU activation.
// This kernel takes the output of a matrix multiplication (N, M),
// divides each element by a scalar 'divisor', and then applies the GELU activation.
__global__ void fused_divide_gelu_kernel(const float* input, float* output, int total_elements, float divisor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // 1. Element-wise division
        float val = input[idx] / divisor;
        
        // 2. GELU activation: x = 0.5 * x * (1 + erf(x / sqrt(2)))
        // Using the approximation commonly found in PyTorch for GELU
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        float gelu_val = 0.5f * val * (1.0f + erff(val * INV_SQRT2_F));
        
        output[idx] = gelu_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_divide_gelu_hip(torch::Tensor input, float divisor) {
    // Ensure input is on CUDA and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous().cuda();
    
    // Get the total number of elements
    auto total_elements = input.numel();
    
    // Create an output tensor with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_divide_gelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        total_elements,              // Total number of elements to process
        divisor                      // Scalar to divide by
    );

    return output;
}
"""

# Load the inline HIP extension
fused_divide_gelu = load_inline(
    name="fused_divide_gelu",
    cpp_sources=matmul_divide_gelu_cpp_source,
    functions=["fused_divide_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear),
    then a fused division by a scalar and GELU activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, input_size, output_size, divisor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(input_size, output_size).cuda()
        self.divisor = divisor
        # Store a reference to the fused HIP operation
        self.fused_divide_gelu_op = fused_divide_gelu

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (matrix multiplication + bias)
        x = self.linear(x)

        # 2. Call the fused HIP kernel for division by 'divisor' and GELU activation
        x = self.fused_divide_gelu_op.fused_divide_gelu_hip(x, self.divisor)
        
        return x