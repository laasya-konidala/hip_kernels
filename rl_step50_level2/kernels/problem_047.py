import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_mish_tanh_cpp_source = """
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

// Fused kernel for Mish and Tanh activations.
// This kernel takes the output of a 3D convolution and applies:
// 1. Mish activation: x * tanh(softplus(x))
// 2. Tanh activation: tanh(x)
// The result of Mish is then passed to Tanh.
__global__ void fused_mish_tanh_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // Apply Mish activation
        float mish_val = mish_activation(val);
        
        // Apply Tanh activation to the result of Mish
        float final_val = tanhf(mish_val);
        
        output[idx] = final_val;
    }
}

// PyTorch wrapper function that launches the fused HIP kernel.
torch::Tensor fused_mish_tanh_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    input = input.contiguous().cuda();
    
    // Create an output tensor with the same shape and data type as the input.
    auto output = torch::empty_like(input);

    // Get the total number of elements.
    auto size = input.numel();

    // Define block and grid dimensions for kernel launch.
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel.
    // The kernel expects raw pointers to float data.
    fused_mish_tanh_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size
    );

    return output;
}
"""

fused_mish_tanh = load_inline(
    name="fused_mish_tanh",
    cpp_sources=conv3d_mish_tanh_cpp_source,
    functions=["fused_mish_tanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, then a fused Mish and Tanh activation
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the CUDA device.
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        
        # Store the loaded inline extension for fused Mish and Tanh activation.
        self.fused_mish_tanh = fused_mish_tanh

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation.
        x = self.conv(x)

        # Call the fused HIP kernel for Mish and Tanh activations.
        x = self.fused_mish_tanh.fused_mish_tanh_hip(x)
        
        return x