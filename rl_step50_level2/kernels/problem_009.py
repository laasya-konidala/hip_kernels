import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_subtract_multiply_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Fused kernel for subtraction, multiplication, and ReLU activation.
// This kernel takes the output of a matrix multiplication (N, M),
// applies a subtraction (x - subtract_val), then a multiplication (x * multiply_val),
// and finally a ReLU activation (max(0, x)).
__global__ void fused_post_matmul_kernel(const float* input, float* output,
                                         float subtract_val, float multiply_val,
                                         int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * M;

    if (idx < total_elements) {
        float val = input[idx];
        
        // 1. Subtraction: x = x - subtract_val
        val = val - subtract_val;
        
        // 2. Multiplication: x = x * multiply_val
        val = val * multiply_val;
        
        // 3. ReLU: x = max(0, x)
        val = fmaxf(0.0f, val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused post-matmul operations.
torch::Tensor fused_post_matmul_hip(torch::Tensor input, float subtract_val, float multiply_val) {
    // Ensure input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor (N, M).
    // The input tensor is the output of a matrix multiplication.
    int N = input.size(0);
    int M = input.size(1);
    int total_elements = N * M;

    // Create an output tensor with the same shape and data type as the input.
    auto output = torch::empty_like(input);

    // Define block and grid dimensions for kernel launch.
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel.
    fused_post_matmul_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        subtract_val,                // Scalar value to subtract
        multiply_val,                // Scalar value to multiply
        N, M                         // Dimensions passed to the kernel
    );

    return output;
}
"""

fused_post_matmul = load_inline(
    name="fused_post_matmul",
    cpp_sources=matmul_subtract_multiply_relu_cpp_source,
    functions=["fused_post_matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, subtract_value, multiply_value):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device.
        self.linear = nn.Linear(in_features, out_features).cuda()
        self.subtract_value = subtract_value
        self.multiply_value = multiply_value
        # Store a reference to the fused HIP operation.
        self.fused_post_matmul_op = fused_post_matmul

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (matrix multiplication).
        # The output shape will be (batch_size, out_features).
        x = self.linear(x)

        # 2. Call the fused HIP kernel for subtraction, multiplication, and ReLU.
        # This replaces:
        # x = x - self.subtract_value
        # x = x * self.multiply_value
        # x = torch.relu(x)
        x = self.fused_post_matmul_op.fused_post_matmul_hip(x, self.subtract_value, self.multiply_value)
        
        return x