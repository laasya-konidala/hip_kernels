import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyPyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
gemm_relu_divide_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Fused kernel for ReLU activation and division by a constant.
// This kernel operates element-wise on the input tensor.
__global__ void fused_relu_divide_kernel(const float* input, float* output, float divisor_val, int size) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        float val = input[idx];
        
        // ReLU: x = torch.relu(x) (i.e., max(0, x))
        val = fmaxf(0.0f, val);
        
        // Division: x = x / divisor
        val = val / divisor_val;
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_relu_divide_hip(torch::Tensor input, float divisor_val) {
    // Ensure the input tensor is on the CUDA device and is of float32 type
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32.");

    // Get the total number of elements in the input tensor
    auto size = input.numel();
    
    // Create an empty output tensor on the CUDA device with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // Calculate kernel launch parameters
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_relu_divide_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        divisor_val,                 // Scalar value for division
        size                         // Total number of elements
    );

    return output;
}
"""

# Load the HIP kernel and its PyTorch wrapper function
fused_relu_divide = load_inline(
    name="fused_relu_divide",
    cpp_sources=gemm_relu_divide_cpp_source,
    functions=["fused_relu_divide_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (nn.Linear),
    then a fused ReLU activation and division by a constant using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, divisor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device
        self.linear = nn.Linear(in_features, out_features).cuda()
        self.divisor = divisor
        # Store a reference to the fused HIP operation for ReLU and division
        self.fused_relu_divide_op = fused_relu_divide

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the linear transformation
        x = self.linear(x)

        # Call the fused HIP kernel for ReLU activation and division
        x = self.fused_relu_divide_op.fused_relu_divide_hip(x, self.divisor)
        
        return x