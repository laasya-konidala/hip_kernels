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
#include <cmath> // For expf, tanhf, fmaxf, fminf

// Fused kernel for Swish, Divide by 2.0, Clamp (-1.0, 1.0), Tanh, and another Clamp (-1.0, 1.0).
// This kernel takes an input tensor, applies the swish activation (x * sigmoid(x)),
// then divides by 2.0, clamps the result between -1.0 and 1.0, applies the tanh activation,
// and finally clamps the result again between -1.0 and 1.0.
__global__ void fused_swish_divide_clamp_tanh_clamp_kernel(const float* input, float* output, int size) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        float val = input[idx];

        // 1. Swish activation: x * sigmoid(x)
        // sigmoid(x) = 1 / (1 + exp(-x))
        float sigmoid_val = 1.0f / (1.0f + expf(-val));
        val = val * sigmoid_val;

        // 2. Divide by 2.0
        val = val / 2.0f;

        // 3. Clamp between -1.0 and 1.0
        val = fmaxf(-1.0f, fminf(1.0f, val));

        // 4. Tanh activation
        val = tanhf(val);

        // 5. Clamp between -1.0 and 1.0 (This clamp is redundant as tanhf already outputs between -1 and 1)
        val = fmaxf(-1.0f, fminf(1.0f, val));

        output[idx] = val;
    }
}

// PyTorch C++ wrapper function that launches the HIP kernel
torch::Tensor fused_swish_divide_clamp_tanh_clamp_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get the total number of elements in the input tensor
    auto size = input.numel();

    // Create an output tensor with the same shape and data type as the input tensor
    auto output = torch::empty_like(input);

    // Define the block size for the kernel launch (a common block size is 256)
    const int block_size = 256;
    // Calculate the number of blocks needed to cover all elements
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel using the <<<blocks, threads>>> syntax
    // The first argument is the number of blocks, and the second is the number of threads per block.
    fused_swish_divide_clamp_tanh_clamp_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        size                         // Total number of elements
    );

    return output;
}
"""

# Load the HIP kernel using load_inline
fused_ops = load_inline(
    name="fused_swish_divide_clamp_tanh_clamp",
    cpp_sources=hip_kernel_source,
    functions=["fused_swish_divide_clamp_tanh_clamp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (nn.Linear), then a fused
    element-wise Swish, division by 2.0, clamp, Tanh, and another clamp
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device
        self.gemm = nn.Linear(in_features, out_features, bias=bias).cuda()
        # Store the loaded fused HIP operation
        self.fused_op = fused_ops

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        x = self.gemm(x)

        # 2. Call the fused HIP kernel for Swish, divide, clamp, Tanh, and another clamp
        x = self.fused_op.fused_swish_divide_clamp_tanh_clamp_hip(x)
        
        return x