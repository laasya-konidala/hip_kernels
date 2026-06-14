import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# HIP kernel for fused scaling and softmax
fused_scale_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, fmaxf

// Kernel for fused scaling and row-wise softmax.
// Each block processes one row (batch element) of the input tensor.
// It computes the max and sum of exponentials for that row,
// then calculates the softmax probabilities for that row.
__global__ void fused_scale_softmax_kernel(const float* input, const float* scale, float* output, int batch_size, int features) {
    // Each block is assigned to process one row (batch element)
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        // Offset for the current row
        long long row_offset = (long long)batch_idx * features;

        // Shared memory for reduction (max and sum).
        // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
        extern __shared__ float s_data[];

        // --- Pass 1: Find max value for numerical stability ---
        // Initialize thread_max_val with the smallest possible float value
        float thread_max_val = -FLT_MAX;
        for (int j = threadIdx.x; j < features; j += blockDim.x) {
            thread_max_val = fmaxf(thread_max_val, input[row_offset + j]);
        }

        // Store the thread's max value in shared memory
        s_data[threadIdx.x] = thread_max_val;
        __syncthreads();

        // Perform parallel reduction in shared memory to find the maximum for the row.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
            }
            __syncthreads();
        }

        // The maximum for the row is now in s_data[0].
        // Only the first thread in the block needs to read this value.
        float max_val = s_data[0];

        // --- Pass 2: Compute sum of exponentials ---
        float thread_sum_exp = 0.0f;
        for (int j = threadIdx.x; j < features; j += blockDim.x) {
            // Apply scaling and then exponentiation
            float scaled_val = scale[0] * input[row_offset + j];
            thread_sum_exp += expf(scaled_val - max_val);
        }

        // Store the thread's sum of exponentials in shared memory
        s_data[threadIdx.x] = thread_sum_exp;
        __syncthreads();

        // Perform parallel reduction in shared memory to get the total sum of exponentials for the row.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        // The sum of exponentials for the row is now in s_data[0].
        // Only the first thread in the block needs to read this value.
        float sum_exp = s_data[0];

        // --- Pass 3: Compute and store softmax probabilities ---
        for (int j = threadIdx.x; j < features; j += blockDim.x) {
            // Apply scaling and then exponentiation
            float scaled_val = scale[0] * input[row_offset + j];
            // Calculate softmax probability
            output[row_offset + j] = expf(scaled_val - max_val) / sum_exp;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_scale_softmax_hip(torch::Tensor input, torch::Tensor scale) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(scale.is_cuda(), "Scale tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(scale.is_floating_point(), "Scale tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(scale.dtype() == torch::kFloat32, "Scale tensor must be float32");
    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (batch_size, features)");
    TORCH_CHECK(scale.dim() == 1 && scale.numel() == 1, "Scale tensor must be a scalar (1-element tensor)");

    // Get dimensions of the input tensor
    int batch_size = input.size(0);
    int features = input.size(1);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    torch::Tensor output = torch::empty_like(input);

    // Each block processes one row. So, the number of blocks equals the batch size.
    int num_blocks = batch_size;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    // It specifies the size of the shared memory array per block.
    fused_scale_softmax_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),     // Pointer to input data
        scale.data_ptr<float>(),    // Pointer to scale data (scalar)
        output.data_ptr<float>(),    // Pointer to output data
        batch_size,                  // Batch size
        features                     // Number of features
    );

    return output;
}
"""

fused_scale_softmax = load_inline(
    name="fused_scale_softmax",
    cpp_sources=fused_scale_softmax_cpp_source,
    functions=["fused_scale_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a matrix multiplication (Gemm), Batch Normalization, and then a fused scaling and Softmax using a custom HIP kernel."""
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, scale_shape=(1,)):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Initialize BatchNorm1d and move it to the GPU
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum).cuda()
        # Initialize the scale parameter and move it to the GPU
        self.scale = nn.Parameter(torch.ones(scale_shape)).cuda()
        # Store a reference to the fused HIP operation for scaling and softmax
        self.fused_scale_softmax_op = fused_scale_softmax

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication (Gemm)
        # Output shape: (batch_size, out_features)
        x = self.gemm(x)

        # 2. Batch Normalization
        # Output shape: (batch_size, out_features)
        x = self.bn(x)

        # 3. Fused Scaling and Softmax
        # The output of BatchNorm (x) is scaled by self.scale, and then Softmax is applied row-wise.
        # Output shape: (batch_size, out_features)
        x = self.fused_scale_softmax_op.fused_scale_softmax_hip(x, self.scale)
        
        return x