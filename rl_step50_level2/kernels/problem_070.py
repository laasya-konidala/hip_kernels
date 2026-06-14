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
#include <cmath> // For expf

// Fused kernel for Sigmoid, Scaling, and Residual Add.
// This kernel takes the output of the GEMM (gemm_out), a scaling factor,
// and the original input to the GEMM (which is used as the residual branch),
// and computes: gemm_out + (scaling_factor * sigmoid(gemm_out))
__global__ void fused_sigmoid_scaling_residual_kernel(
    const float* gemm_out,
    const float* original_x,
    float* output,
    float scaling_factor,
    int size) {
    
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        float val = gemm_out[idx];
        
        // 1. Sigmoid: val = sigmoid(val)
        // sigmoid(x) = 1 / (1 + exp(-x))
        float sigmoid_val = 1.0f / (1.0f + expf(-val));
        
        // 2. Scaling: scaled_val = scaling_factor * sigmoid_val
        float scaled_val = scaling_factor * sigmoid_val;
        
        // 3. Residual Add: output = scaled_val + original_x[idx]
        output[idx] = scaled_val + original_x[idx];
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_sigmoid_scaling_residual_hip(
    torch::Tensor gemm_out,
    torch::Tensor original_x,
    float scaling_factor) {
    
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    gemm_out = gemm_out.contiguous();
    original_x = original_x.contiguous();

    // Get the total number of elements
    int size = gemm_out.numel();

    // Create an output tensor with the same shape and data type as the input 'gemm_out'
    auto output = torch::zeros_like(gemm_out);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_sigmoid_scaling_residual_kernel<<<num_blocks, block_size>>>(
        gemm_out.data_ptr<float>(),     // Pointer to GEMM output data
        original_x.data_ptr<float>(),    // Pointer to original input data (residual branch)
        output.data_ptr<float>(),        // Pointer to output data
        scaling_factor,                  // Scalar value for scaling
        size                             // Total number of elements
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
fused_ops = load_inline(
    name="fused_sigmoid_scaling_residual_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_sigmoid_scaling_residual_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (nn.Linear), then a fused
    Sigmoid, Scaling, and Residual Add using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(input_size, hidden_size).cuda()
        self.scaling_factor = scaling_factor
        # Store the loaded HIP function for fused operations
        self.fused_sigmoid_scaling_residual = fused_ops.fused_sigmoid_scaling_residual_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        # The output 'x' here will serve as both the input to sigmoid and the residual branch.
        x = self.gemm(x)

        # 2. Call the fused HIP kernel for Sigmoid, Scaling, and Residual Add
        # The 'x' tensor is used as both the input to sigmoid and the residual branch.
        # The 'original_x' argument is the same as 'x' because the GEMM output is its own residual.
        x = self.fused_sigmoid_scaling_residual(x, x, self.scaling_factor)
        
        return x