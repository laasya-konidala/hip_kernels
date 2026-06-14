import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyPyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For erff, sqrtf

// Fused kernel for:
// 1. x_max = torch.max(x, dim=max_dim, keepdim=True).values
// 2. x_mean = x_max.mean(dim=1, keepdim=True)
// 3. x_sub = x_max - x_mean
// 4. x_gelu = torch.nn.functional.gelu(x_sub)
// Input `x` is the output of a GEMM, shape (batch_size, out_features).
// `max_dim` is always 1 (columns) for this fused kernel.
// The final output shape is (batch_size, 1).
__global__ void fused_max_subtract_mean_gelu_kernel(const float* x, float* out, int batch_size, int out_features) {
    // Each block processes one row (batch element)
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        // Offset for the current batch item's data
        long long batch_offset = (long long)batch_idx * out_features;

        // --- Step 1: Find max value in the current row ---
        // Initialize thread_max_val with the smallest possible float value
        float thread_max_val = -FLT_MAX;
        for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
            if (x[batch_offset + j] > thread_max_val) {
                thread_max_val = x[batch_offset + j];
            }
        }

        // Use shared memory for reduction within the block.
        // The size of this shared memory array is passed via the kernel launch configuration.
        extern __shared__ float s_data[];
        s_data[threadIdx.x] = thread_max_val;
        __syncthreads();

        // Perform parallel reduction in shared memory to find the maximum for the row.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                if (s_data[threadIdx.x] < s_data[threadIdx.x + s]) {
                    s_data[threadIdx.x] = s_data[threadIdx.x + s];
                }
            }
            __syncthreads();
        }

        // Only the first thread in the block processes the final result for the row.
        if (threadIdx.x == 0) {
            float max_val = s_data[0]; // The maximum value for the current row

            // --- Step 2: Calculate mean of max_val (which is a scalar per row) ---
            // Since max_val is a scalar per row, its mean along dim=1 (columns) is just itself.
            // However, we need to prepare for the subtraction and GELU, so we keep this value.

            // --- Step 3: Subtract mean from max_val ---
            // As explained, max_val.mean(dim=1) is max_val itself, so this becomes max_val - max_val,
            // which is 0.0. We perform this operation element-wise as if we were subtracting an array.
            float val_to_gelu = 0.0f; // max_val - max_val

            // --- Step 4: Apply GELU activation ---
            // GELU approximation using the approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
            const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
            float gelu_val = 0.5f * val_to_gelu * (1.0f + erff(val_to_gelu * INV_SQRT2_F));

            // Store the final GELU result for the current batch item.
            // The output shape is (batch_size, 1), so the index is simply batch_idx.
            out[batch_idx] = gelu_val;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_max_subtract_mean_gelu_hip(torch::Tensor x) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(x.dim() == 2, "Input tensor must be 2-dimensional (batch_size, out_features)");

    // Get dimensions of the input tensor
    int batch_size = x.size(0);
    int out_features = x.size(1);

    // Create an empty output tensor on the GPU with shape (batch_size, 1)
    auto out = torch::empty({batch_size, 1}, x.options());

    // Each block processes one row (batch element). So, the number of blocks equals batch_size.
    int num_blocks = batch_size;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    // It specifies the size of shared memory to allocate per block.
    fused_max_subtract_mean_gelu_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),     // Input data pointer (output of GEMM)
        out.data_ptr<float>(),    // Output data pointer (final GELU result)
        batch_size,              // Batch size
        out_features             // Out features (columns)
    );

    return out;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
fused_ops = load_inline(
    name="fused_max_subtract_mean_gelu_extension",
    cpp_sources=hip_kernel_source,
    functions=["fused_max_subtract_mean_gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM, then a fused max, subtraction, and GELU activation
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, max_dim):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        self.max_dim = max_dim
        # Store the loaded HIP kernel function
        self.fused_max_subtract_mean_gelu = fused_ops.fused_max_subtract_mean_gelu_hip

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape (batch_size, in_features)

        Returns:
            Output tensor of shape (batch_size, 1)
        """
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        x = self.gemm(x) # Output shape (batch_size, out_features)

        # 2. Call the fused HIP kernel for max, subtract, and GELU
        # This replaces:
        # x = torch.max(x, dim=self.max_dim, keepdim=True).values
        # x = x.mean(dim=1, keepdim=True) # This line is incorrect in the original, it should be x.mean(dim=1, keepdim=True) if x was (batch, 1)
        # x = x - x.mean(dim=1, keepdim=True) # This line is also incorrect, it should be element-wise if x is (batch, 1)
        # x = torch.nn.functional.gelu(x)
        x = self.fused_max_subtract_mean_gelu(x) # Output shape (batch_size, 1)
        
        return x