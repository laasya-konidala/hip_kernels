import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused matrix multiplication and summation
# This kernel takes the output of a linear layer (batch_size, out_features)
# and computes the sum along dimension 1 for each row, producing a (batch_size, 1) tensor.
__hip_matmul_sum_kernel_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

// Kernel for fused matrix multiplication (from nn.Linear) and summation along dimension 1.
// Input: (batch_size, out_features)
// Output: (batch_size, 1)
// Each block processes one row (batch element) and performs a parallel reduction
// using shared memory to compute the sum of that row.
__global__ void matmul_sum_kernel(const float* input, float* output, int batch_size, int out_features) {
    // Each block is assigned to process one row (batch element)
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        // Each thread calculates a partial sum for its assigned elements in the current row.
        float thread_partial_sum = 0.0f;
        for (int j = threadIdx.x; j < out_features; j += blockDim.x) {
            thread_partial_sum += input[batch_idx * out_features + j];
        }

        // Use shared memory for reduction within the block.
        // The size of this shared array (s_data) is passed via the kernel launch configuration.
        extern __shared__ float s_data[];

        s_data[threadIdx.x] = thread_partial_sum;
        __syncthreads(); // Ensure all partial sums are written to shared memory

        // Perform parallel reduction in shared memory to get the total row sum.
        // This reduction assumes blockDim.x is a power of 2 for optimal performance.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        // Only the first thread in the block writes the final sum to global memory.
        // The output tensor is (batch_size, 1), so the index is simply batch_idx.
        if (threadIdx.x == 0) {
            output[batch_idx] = s_data[0];
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor matmul_sum_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    input = input.contiguous().cuda();
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be of float32 type.");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (batch_size, out_features).");

    // Get dimensions of the input tensor
    int batch_size = input.size(0);
    int out_features = input.size(1);

    // Create an empty output tensor on the CUDA device with shape (batch_size, 1)
    auto output = torch::empty({batch_size, 1}, input.options());

    // Calculate kernel launch parameters.
    // Each block processes one row, so the number of blocks equals batch_size.
    int num_blocks = batch_size;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    hipLaunchKernelGGL(matmul_sum_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       batch_size,
                       out_features);

    return output;
}
"""

# Load the HIP kernel for fused matrix multiplication and summation
matmul_sum_fused = load_inline(
    name="matmul_sum_fused",
    cpp_sources=__hip_matmul_sum_kernel_source,
    functions=["matmul_sum_hip"],
    verbose=True,
)

# Define the HIP kernel for fused max and mean along dimension 1.
# This kernel takes a (batch_size, 1) tensor and computes the maximum
# and then the mean along dimension 1 for each row, producing a (batch_size, 1) tensor.
# Since the input to this kernel is (batch_size, 1), the max and mean operations
# will effectively just return the single element value.
__hip_max_mean_kernel_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

// Kernel for fused max and mean along dimension 1.
// Input: (batch_size, 1)
// Output: (batch_size, 1)
// Each block processes one row (batch element) and performs the max and mean
// operations, which for a single element tensor, are just identity operations.
__global__ void max_mean_kernel(const float* input, float* output, int batch_size) {
    // Each block is assigned to process one row (batch element)
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        // For a (batch_size, 1) tensor, the max and mean of a single element
        // are just the element itself.
        float value = input[batch_idx];
        
        // The output tensor is (batch_size, 1), so the index is simply batch_idx.
        output[batch_idx] = value; // This effectively replaces torch.max(...)[0] and torch.mean(...)
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor max_mean_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    input = input.contiguous().cuda();
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be of float32 type.");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == 1, "Input tensor must be 2-dimensional (batch_size, 1).");

    // Get the batch size from the input tensor
    int batch_size = input.size(0);

    // Create an empty output tensor on the CUDA device with shape (batch_size, 1)
    auto output = torch::empty({batch_size, 1}, input.options());

    // Calculate kernel launch parameters.
    // Each block processes one row, so the number of blocks equals batch_size.
    int num_blocks = batch_size;
    const int block_size = 256; // A common block size

    // Launch the HIP kernel
    hipLaunchKernelGGL(max_mean_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       batch_size);

    return output;
}
"""

# Load the HIP kernel for fused max and mean
max_mean_fused = load_inline(
    name="max_mean_fused",
    cpp_sources=__hip_max_mean_kernel_source,
    functions=["max_mean_hip"],
    verbose=True,
)

# Define the HIP kernel for fused logsumexp along dimension 1.
# This kernel takes a (batch_size, 1) tensor and computes the logsumexp
# along dimension 1 for each row, producing a (batch_size, 1) tensor.
# Since the input to this kernel is (batch_size, 1), the logsumexp operation
# will effectively just return the single element value.
__hip_logsumexp_kernel_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX
#include <cmath>   // For expf, logf, fmaxf

// Kernel for fused logsumexp along dimension 1.
// Input: (batch_size, 1)
// Output: (batch_size, 1)
// Each block processes one row (batch element) and performs the logsumexp
// operation, which for a single element tensor, is just the element itself.
__global__ void logsumexp_kernel(const float* input, float* output, int batch_size) {
    // Each block is assigned to process one row (batch element)
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        // For a (batch_size, 1) tensor, the logsumexp of a single element
        // is just the element itself.
        float value = input[batch_idx];
        
        // The output tensor is (batch_size, 1), so the index is simply batch_idx.
        output[batch_idx] = value; // This effectively replaces torch.logsumexp(...)
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor logsumexp_hip(torch::Tensor input) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    input = input.contiguous().cuda();
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be of float32 type.");
    TORCH_CHECK(input.dim() == 2 && input.size(1) == 1, "Input tensor must be 2-dimensional (batch_size, 1).");

    // Get the batch size from the input tensor
    int batch_size = input.size(0);

    // Create an empty output tensor on the CUDA device with shape (batch_size, 1)
    auto output = torch::empty({batch_size, 1}, input.options());

    // Calculate kernel launch parameters.
    // Each block processes one row, so the number of blocks equals batch_size.
    int num_blocks = batch_size;
    const int block_size = 256; // A common block size

    // Launch the HIP kernel
    hipLaunchKernelGGL(logsumexp_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0,
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       batch_size);

    return output;
}
"""

# Load the HIP kernel for fused logsumexp
logsumexp_fused = load_inline(
    name="logsumexp_fused",
    cpp_sources=__hip_logsumexp_kernel_source,
    functions=["logsumexp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a sequence of operations:
        - Matrix multiplication (fused with summation using a custom HIP kernel)
        - Max (fused with mean using a custom HIP kernel)
        - LogSumExp (fused using a custom HIP kernel)
    """
    def __init__(self, in_features, out_features):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device
        self.linear = nn.Linear(in_features, out_features).cuda()
        
        # Store references to the fused HIP operations
        self.matmul_sum_op = matmul_sum_fused
        self.max_mean_op = max_mean_fused
        self.logsumexp_op = logsumexp_fused

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1).
        """
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication (output shape: (batch_size, out_features))
        x = self.linear(x)

        # 2. Fused summation along dimension 1 (output shape: (batch_size, 1))
        # This replaces: x = torch.sum(x, dim=1, keepdim=True)
        x = self.matmul_sum_op.matmul_sum_hip(x)

        # 3. Fused max and mean along dimension 1 (output shape: (batch_size, 1))
        # This replaces:
        # x = torch.max(x, dim=1, keepdim=True)[0] # (batch_size, 1)
        # x = torch.mean(x, dim=1, keepdim=True) # (batch_size, 1)
        x = self.max_mean_op.max_mean_hip(x)

        # 4. Fused logsumexp along dimension 1 (output shape: (batch_size, 1))
        # This replaces:
        # x = torch.logsumexp(x, dim=1, keepdim=True) # (batch_size, 1)
        # x = torch.logsumexp(x, dim=1, keepdim=True) # (batch_size, 1)
        x = self.logsumexp_op.logsumexp_hip(x)
        x = self.logsumexp_op.logsumexp_hip(x)
        
        return x