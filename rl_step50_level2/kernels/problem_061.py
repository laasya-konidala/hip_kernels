import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_relu_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, which is often used for ReLU

// Fused kernel for ReLU activation after a transposed convolution.
// This kernel assumes NCDHW format for input and output tensors.
__global__ void conv_transpose_relu_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    int total_elements = N * C * D * H * W;
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c_idx = (idx / (D * H * W)) % C;
        int c_idx = (idx / (D * H * W)) % C;

        // ReLU: output = max(0, input)
        // Using fmaxf(0.0f, input[idx]) for ReLU activation
        output[idx] = fmaxf(0.0f, input[idx]);
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor conv_transpose_relu_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the CUDA device with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * D * H * W;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W                // Dimensions passed to the kernel
    );

    return output;
}
"""

# Load the HIP kernel and its Python wrapper function
conv_transpose_relu = load_inline(
    name="conv_transpose_relu",
    cpp_sources=conv_transpose_relu_kernel_source,
    functions=["conv_transpose_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed 3D convolution, then a fused ReLU activation
    using a custom HIP kernel, and finally applies group normalization.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, bias=False):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the CUDA device
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, bias=bias).cuda()
        # Initialize the group normalization layer and move it to the CUDA device
        self.group_norm = nn.GroupNorm(num_groups=groups, num_channels=out_channels).cuda()
        
        # Store a reference to the fused HIP operation for ReLU activation
        self.relu_op = conv_transpose_relu

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Apply the fused ReLU activation using the custom HIP kernel
        x = self.relu_op.conv_transpose_relu_hip(x)
        
        # Apply group normalization
        x = self.group_norm(x)
        
        return x

batch_size = 16
in_channels = 64
out_channels = 128
D, H, W = 32, 32, 32
kernel_size = 3
groups = 8
bias = False

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, groups, bias]