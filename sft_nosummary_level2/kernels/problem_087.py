import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_subtract_subtract_mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf

// Fused kernel for element-wise subtraction (twice) followed by Mish activation.
// This kernel takes the output of a convolution (input tensor), subtracts two constant values,
// and then applies the Mish activation function: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x)).
__global__ void conv_subtract_subtract_mish_kernel(const float* input, float* output, int total_elements,
                                                   float subtract_value_1, float subtract_value_2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        float val = input[idx];
        
        // Apply first subtraction
        val = val - subtract_value_1;
        
        // Apply second subtraction
        val = val - subtract_value_2;
        
        // Apply Mish activation: x * tanh(softplus(x))
        // where softplus(x) = logf(1.0f + expf(x))
        float softplus_val = logf(1.0f + expf(val));
        float mish_val = val * tanhf(softplus_val);
        
        output[idx] = mish_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor conv_subtract_subtract_mish_hip(torch::Tensor input, float subtract_value_1, float subtract_value_2) {
    // Ensure input is on CUDA device and is float type
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32.");

    // Create an empty output tensor on the same device as input with the same shape and data type
    auto output = torch::empty_like(input);

    int total_elements = input.numel();
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    hipLaunchKernelGGL(conv_subtract_subtract_mish_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       0, // shared memory size (not used in this kernel)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       total_elements,
                       subtract_value_1,
                       subtract_value_2);

    return output;
}
"""

conv_subtract_subtract_mish = load_inline(
    name="conv_subtract_subtract_mish",
    cpp_sources=conv_subtract_subtract_mish_cpp_source,
    functions=["conv_subtract_subtract_mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2) -> None:
        super().__init__()
        # Initialize the convolution layer and move it to the CUDA device
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store subtraction values to be passed to the fused kernel
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2
        
        # Load the fused HIP kernel
        self.fused_op = conv_subtract_subtract_mish

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for the remaining operations:
        # x = x - self.subtract_value_1
        # x = x - self.subtract_value_2
        # x = torch.nn.functional.mish(x)
        return self.fused_op.conv_subtract_subtract_mish_hip(x, self.subtract_value_1, self.subtract_value_2)