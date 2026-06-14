import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyPyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused element-wise multiplication and LeakyReLU
fused_mul_leakyrelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

// Fused kernel for element-wise multiplication by a scalar and LeakyReLU.
// This kernel takes an input tensor, multiplies each element by a scalar multiplier,
// and then applies the LeakyReLU activation with a given negative slope.
// The operation can be described as: output[idx] = (input[idx] * multiplier) if (input[idx] * multiplier) > 0 else (input[idx] * multiplier) * negative_slope.
__global__ void fused_mul_leakyrelu_kernel(const float* input, float* output, int size, float multiplier, float negative_slope) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx] * multiplier;
        output[idx] = (val > 0.0f) ? val : val * negative_slope;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused multiplication and LeakyReLU.
torch::Tensor fused_mul_leakyrelu_hip(torch::Tensor input, float multiplier, float negative_slope) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get the total number of elements in the input tensor.
    auto size = input.numel();

    // Create an output tensor with the same shape and data type as the input tensor.
    auto output = torch::zeros_like(input);

    // Define the block size and calculate the number of blocks needed for a grid launch.
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel using the calculated grid and block dimensions.
    fused_mul_leakyrelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        size,                        // Total number of elements
        multiplier,                  // Scalar multiplier
        negative_slope               // Negative slope for LeakyReLU
    );

    return output;
}
"""

# Load the fused HIP kernel and its PyTorch wrapper function.
fused_mul_leakyrelu = load_inline(
    name="fused_mul_leakyrelu",
    cpp_sources=fused_mul_leakyrelu_cpp_source,
    functions=["fused_mul_leakyrelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Gemm (nn.Linear), then a fused element-wise
    multiplication by a scalar and LeakyReLU activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, multiplier, negative_slope):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device.
        self.gemm = nn.Linear(in_features, out_features).cuda()
        self.multiplier = multiplier
        self.negative_slope = negative_slope
        # Store a reference to the fused HIP operation for multiplication and LeakyReLU.
        self.fused_mul_leakyrelu_op = fused_mul_leakyrelu

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the linear transformation.
        x = self.gemm(x)

        # Call the fused HIP kernel for element-wise multiplication and LeakyReLU.
        # The multiplier and negative_slope are passed as scalar arguments.
        x = self.fused_mul_leakyrelu_op.fused_mul_leakyrelu_hip(x, self.multiplier, self.negative_slope)
        
        return x