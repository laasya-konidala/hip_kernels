import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_sub_sub_mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, tanhf

// Helper function for Mish activation
__device__ float mish_activation(float x) {
    // Mish(x) = x * tanh(softplus(x))
    // softplus(x) = log(1 + exp(x))
    float exp_val = expf(x);
    float softplus_val = logf(1.0f + exp_val);
    float tanh_val = tanhf(softplus_val);
    return x * tanh_val;
}

// Fused kernel for element-wise subtraction (twice), and Mish activation.
// This kernel takes an input tensor, subtracts two constant values from each element,
// and then applies the Mish activation function element-wise.
__global__ void fused_sub_sub_mish_kernel(const float* input, float* output, int size, float subtract_value_1, float subtract_value_2) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // Apply first subtraction
        val = val - subtract_value_1;
        
        // Apply second subtraction
        val = val - subtract_value_2;
        
        // Apply Mish activation
        val = mish_activation(val);
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused operations.
torch::Tensor fused_sub_sub_mish_hip(torch::Tensor input, float subtract_value_1, float subtract_value_2) {
    // Ensure input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    input = input.contiguous().cuda();
    
    // Create an output tensor with the same shape and data type as the input.
    auto output = torch::empty_like(input);

    // Get the total number of elements in the tensor.
    auto size = input.numel();

    // Define block and grid dimensions for kernel launch.
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel.
    // The kernel expects a pointer to the input data, a pointer to the output data,
    // the total number of elements, and the two subtraction values.
    fused_sub_sub_mish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        subtract_value_1,
        subtract_value_2
    );

    return output;
}
"""

# Load the inline HIP extension.
fused_sub_sub_mish = load_inline(
    name="fused_sub_sub_mish",
    cpp_sources=conv_sub_sub_mish_cpp_source,
    functions=["fused_sub_sub_mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a convolution, then a fused double subtraction
    and Mish activation using a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, subtract_value_1, subtract_value_2):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU.
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        
        # Store subtraction values to be passed to the fused kernel.
        self.subtract_value_1 = subtract_value_1
        self.subtract_value_2 = subtract_value_2
        
        # Store a reference to the fused HIP operation.
        self.fused_sub_sub_mish_op = fused_sub_sub_mish

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation.
        x = self.conv(x)

        # Call the fused HIP kernel for the double subtraction and Mish activation.
        x = self.fused_sub_sub_mish_op.fused_sub_sub_mish_hip(x, self.subtract_value_1, self.subtract_value_2)
        
        return x