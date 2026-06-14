import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_gelu_globalavgpool_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff, sqrtf

// GELU approximation function
__device__ inline float gelu_approx(float x) {
    // GELU approximation using erf: 0.5 * x * (1 + erf(x / sqrt(2)))
    const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
    return 0.5f * x * (1.0f + erff(x * INV_SQRT2_F));
}

// Kernel for GELU followed by Global Average Pooling
// This kernel takes an NCHW tensor, applies GELU element-wise,
// and then calculates the average of each (N, C) slice across H and W dimensions,
// effectively performing global average pooling on the GELU output.
__global__ void gelu_globalavgpool_kernel(const float* input, float* output, int N, int C, int H, int W) {
    // Each block processes one (N, C) slice
    int nc_idx = blockIdx.x;

    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the total number of elements in one (H, W) slice
    long long spatial_elements_per_slice = (long long)H * W;

    // Calculate the starting index for the current (N, C) slice in the input tensor (NCHW format)
    long long input_slice_offset = (long long)n * C * spatial_elements_per_slice + (long long)c * spatial_elements_per_slice;

    // Dynamically allocated shared memory for reduction.
    // The size is blockDim.x * sizeof(float).
    extern __shared__ float s_sum[];

    float thread_partial_sum = 0.0f;
    // Each thread processes multiple elements from the current (N, C) slice
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = input[input_slice_offset + i];
        // Apply GELU approximation
        val = gelu_approx(val);
        thread_partial_sum += val;
    }

    // Store the thread's partial sum in shared memory
    s_sum[threadIdx.x] = thread_partial_sum;
    __syncthreads();

    // Perform parallel reduction in shared memory
    // This loop assumes blockDim.x is a power of 2 for optimal performance
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_sum[threadIdx.x] += s_sum[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Only the first thread (threadIdx.x == 0) writes the final result
    if (threadIdx.x == 0) {
        float total_sum_for_slice = s_sum[0];
        float mean_val = total_sum_for_slice / spatial_elements_per_slice;
        
        // Write to output tensor (which has shape N, C)
        // The flattened index for (n, c) in an N x C tensor is n * C + c
        output[(long long)n * C + c] = mean_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor gelu_globalavgpool_hip(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous().cuda();

    // Get dimensions of the input tensor (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Output tensor will have shape (N, C) after global average pooling
    auto output = torch::zeros({N, C}, input.options());

    // Each block processes one (N, C) pair. So, num_blocks = N * C.
    int num_nc_pairs = N * C; 
    const int block_size = 256; // A common block size, adjust for optimal performance
    int num_blocks = num_nc_pairs; 

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    // It specifies the size of shared memory to allocate per block.
    gelu_globalavgpool_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data (N, C)
        N, C, H, W                   // Dimensions passed to the kernel
    );

    return output;
}
"""

# Load the custom HIP kernel
conv_gelu_globalavgpool = load_inline(
    name="conv_gelu_globalavgpool",
    cpp_sources=conv_gelu_globalavgpool_cpp_source,
    functions=["gelu_globalavgpool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Store the custom GELU + GlobalAvgPool kernel
        self.gelu_globalavgpool = conv_gelu_globalavgpool

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the custom HIP kernel for GELU and Global Average Pooling
        # This replaces:
        # x = torch.nn.functional.gelu(x)
        # x = torch.nn.functional.adaptive_avg_pool2d(x, 1)
        # x = x.squeeze(-1).squeeze(-1)
        x = self.gelu_globalavgpool.gelu_globalavgpool_hip(x)
        
        return x