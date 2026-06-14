import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused GELU and ReLU activation
fused_gelu_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, sqrtf

// Helper function for GELU activation
// GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
__device__ inline float gelu_activation(float x) {
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Fused kernel for GELU and ReLU activation.
// This kernel takes an input tensor, applies GELU to each element,
// and then applies the ReLU activation (max(0, x)) to the GELU output.
__global__ void fused_gelu_relu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // Apply GELU activation
        val = gelu_activation(val);
        
        // Apply ReLU activation (max(0, val))
        val = (val > 0.0f) ? val : 0.0f;
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused GELU and ReLU.
torch::Tensor fused_gelu_relu_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    input = input.contiguous().cuda();
    
    // Get the total number of elements in the input tensor.
    auto size = input.numel();
    
    // Create an output tensor with the same shape and data type as the input.
    auto output = torch::zeros_like(input);

    // Define the block size and calculate the number of blocks needed.
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel.
    // The kernel is launched with `num_blocks` blocks, each containing `block_size` threads.
    fused_gelu_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        size                         // Total number of elements
    );

    return output;
}
"""

# Load the fused GELU and ReLU kernel using torch.utils.cpp_extension.load_inline
fused_gelu_relu = load_inline(
    name="fused_gelu_relu",
    cpp_sources=fused_gelu_relu_cpp_source,
    functions=["fused_gelu_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM, BatchNorm, and then a fused GELU and ReLU activation
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device.
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Initialize the batch normalization layer and move it to the CUDA device.
        self.batch_norm = nn.BatchNorm1d(out_features).cuda()
        
        # Store a reference to the fused GELU and ReLU activation function.
        self.fused_gelu_relu = fused_gelu_relu

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM).
        x = self.gemm(x)

        # 2. Perform Batch Normalization.
        x = self.batch_norm(x)

        # 3. Call the fused HIP kernel for GELU and ReLU activation.
        x = self.fused_gelu_relu.fused_gelu_relu_hip(x)
        
        return x