import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused element-wise addition, Swish, Tanh, GELU, and Hardtanh activations.
# This kernel takes the output of a matrix multiplication (N, M),
# an addition value (M,), and produces the final output (N, M).
fused_activations_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, tanhf, sqrtf

// Helper function for GELU approximation
__device__ float gelu_approx(float x) {
    // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

__global__ void fused_activations_kernel(const float* matmul_out, const float* add_value, float* out, int N, int M) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * M;

    if (idx < total_elements) {
        // Calculate row and column indices
        int row = idx / M;
        int col = idx % M;

        // 1. Element-wise addition: x = matmul_out[row][col] + add_value[col]
        float x = matmul_out[idx] + add_value[col];

        // 2. Swish activation: x = x * sigmoid(x)
        // sigmoid(x) = 1 / (1 + exp(-x))
        float sigmoid_x = 1.0f / (1.0f + expf(-x));
        x = x * sigmoid_x;

        // 3. Tanh activation: x = tanhf(x)
        x = tanhf(x);

        // 4. GELU activation: x = gelu_approx(x)
        x = gelu_approx(x);

        // 5. Hardtanh activation: x = (x > 1) ? 1 : ((x < -1) ? -1 : x)
        x = (x > 1.0f) ? 1.0f : ((x < -1.0f) ? -1.0f : x);

        out[idx] = x;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_activations_hip(torch::Tensor matmul_out, torch::Tensor add_value) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    matmul_out = matmul_out.contiguous();
    add_value = add_value.contiguous();

    // Get dimensions
    int N = matmul_out.size(0); // batch_size
    int M = matmul_out.size(1); // out_features

    // Create output tensor with the same shape and options (dtype, device) as matmul_out
    auto out = torch::zeros_like(matmul_out);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int total_elements = N * M;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_activations_kernel<<<num_blocks, block_size>>>(
        matmul_out.data_ptr<float>(),     // Pointer to matmul output data (N, M)
        add_value.data_ptr<float>(),      // Pointer to add_value data (M,)
        out.data_ptr<float>(),            // Pointer to output data (N, M)
        N,                               // Number of rows
        M                                // Number of columns
    );

    return out;
}
"""

# Load the HIP kernel and its Python wrapper function
fused_activations = load_inline(
    name="fused_activations",
    cpp_sources=fused_activations_cpp_source,
    functions=["fused_activations_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication, then a fused
    element-wise addition, Swish, Tanh, GELU, and Hardtanh activation functions
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, add_value_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        # Initialize the addition parameter and move it to the GPU
        self.add_value = nn.Parameter(torch.randn(add_value_shape)).cuda()
        
        # Store a reference to the fused HIP operations
        self.fused_activations_op = fused_activations

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the matrix multiplication
        # Output shape: (batch_size, out_features)
        x = self.matmul(x)

        # 2. Call the fused HIP kernel for element-wise addition, Swish, Tanh, GELU, and Hardtanh
        # This replaces:
        # x = x + self.add_value
        # x = torch.sigmoid(x) * x # Swish
        # x = torch.tanh(x)
        # x = torch.nn.functional.gelu(x) # GELU
        # x = torch.nn.functional.hardtanh(x, min_val=-1, max_val=1) # Hardtanh
        x = self.fused_activations_op.fused_activations_hip(x, self.add_value)
        
        return x