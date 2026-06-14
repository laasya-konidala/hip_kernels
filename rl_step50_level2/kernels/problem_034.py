import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused GELU and scaling
fused_gelu_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff

// Helper function for GELU activation
__device__ inline float gelu_activation(float x) {
    // GELU approximation using the approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Fused kernel for GELU activation and element-wise scaling.
__global__ void fused_gelu_scale_kernel(const float* input, float* output, float scaling_factor, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // 1. GELU activation
        val = gelu_activation(val);
        
        // 2. Element-wise scaling
        val = val * scaling_factor;
        
        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel for fused GELU and scaling.
torch::Tensor fused_gelu_scale_hip(torch::Tensor input, float scaling_factor) {
    // Ensure input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get the total number of elements in the input tensor.
    auto size = input.numel();
    
    // Create an output tensor with the same shape and data type as the input.
    auto output = torch::empty_like(input);

    // Define block and grid dimensions for kernel launch.
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel.
    // The kernel expects raw pointers to float data.
    fused_gelu_scale_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        scaling_factor,
        size
    );

    return output;
}
"""

# Load the fused HIP kernel for GELU and scaling
fused_gelu_scale = load_inline(
    name="fused_gelu_scale",
    cpp_sources=fused_gelu_scale_cpp_source,
    functions=["fused_gelu_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, layer normalization,
    and then a fused GELU activation and scaling using a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True, eps=1e-5, scaling_factor=1.0):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the CUDA device.
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias).cuda()
        # Initialize the layer normalization layer and move it to the CUDA device.
        self.layer_norm = nn.LayerNorm(out_channels, eps=eps).cuda()
        
        # Store the scaling factor.
        self.scaling_factor = scaling_factor
        
        # Store a reference to the fused HIP kernel for GELU and scaling.
        self.fused_gelu_scale_op = fused_gelu_scale

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation.
        x = self.conv_transpose(x)
        
        # Perform layer normalization.
        x = self.layer_norm(x)
        
        # Call the fused HIP kernel for GELU activation and scaling.
        x = self.fused_gelu_scale_op.fused_gelu_scale_hip(x, self.scaling_factor)
        
        return x