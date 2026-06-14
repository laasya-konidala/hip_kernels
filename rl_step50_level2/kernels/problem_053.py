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
#include <cmath> // For erff, fmaxf, fminf

// GELU approximation function
// This is an approximation of the GELU activation function.
// It uses the approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
// where erf is the error function.
__device__ inline float gelu_approx(float x) {
    // Constant for 1 / sqrt(2)
    const float INV_SQRT2_F = 0.70710678118f;
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Fused kernel for scaling, Hardtanh, and GELU activation.
// This kernel takes an input tensor, applies a scaling factor,
// then a Hardtanh activation (clipping values between min_val and max_val),
// and finally a GELU activation (using an approximation).
__global__ void fused_scale_hardtanh_gelu_kernel(
    const float* input,
    float* output,
    int size,
    float scaling_factor,
    float hardtanh_min,
    float hardtanh_max
) {
    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < size) {
        float val = input[idx];

        // 1. Scaling: x = x * scaling_factor
        val = val * scaling_factor;

        // 2. Hardtanh: x = max(min_val, min(x, max_val))
        // This is a fused max(min(x, max_val), min_val) to ensure the order of operations.
        val = fmaxf(hardtanh_min, fminf(val, hardtanh_max));

        // 3. GELU: x = gelu_approx(x)
        val = gelu_approx(val);

        output[idx] = val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_scale_hardtanh_gelu_hip(
    torch::Tensor input,
    float scaling_factor,
    float hardtanh_min,
    float hardtanh_max
) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get the total number of elements in the input tensor.
    auto size = input.numel();

    // Create an output tensor with the same shape and data type as the input.
    auto output = torch::zeros_like(input);

    // Define the block size for the kernel launch.
    // A common block size is 256, which is often a good balance for most GPUs.
    const int block_size = 256;

    // Calculate the number of blocks needed to cover all elements.
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel using the <<<blocks, threads>>> syntax.
    // The kernel is launched with `num_blocks` blocks, each containing `block_size` threads.
    fused_scale_hardtanh_gelu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        size,                        // Total number of elements
        scaling_factor,              // Scaling factor
        hardtanh_min,                // Hardtanh min value
        hardtanh_max                 // Hardtanh max value
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
# This compiles the C++ wrapper and the HIP kernel into a PyTorch extension.
fused_ops = load_inline(
    name="fused_scale_hardtanh_gelu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_scale_hardtanh_gelu_hip"],
    verbose=True, # Set to True for detailed compilation output, useful for debugging.
)

# Create a PyTorch module that uses the fused HIP kernel for the specified operations.
class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (nn.Linear), then a fused
    scaling, Hardtanh, and GELU activation using a custom HIP kernel
    for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, scaling_factor, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device.
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Store the scaling factor and Hardtanh parameters.
        self.scaling_factor = scaling_factor
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max
        # Store a reference to the fused HIP operation.
        self.fused_scale_hardtanh_gelu = fused_ops.fused_scale_hardtanh_gelu_hip

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the linear transformation (GEMM).
        x = self.gemm(x)

        # Call the fused HIP kernel for scaling, Hardtanh, and GELU.
        x = self.fused_scale_hardtanh_gelu(
            x,
            self.scaling_factor,
            self.hardtanh_min,
            self.hardtanh_max
        )
        
        return x