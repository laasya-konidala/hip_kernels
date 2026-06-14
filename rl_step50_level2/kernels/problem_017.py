import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_instance_norm_divide_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for Instance Normalization and element-wise division.
// It processes NCHW tensors (N, C, H, W).
// For each (N, C) slice, it calculates mean and variance over (H, W) spatial dimensions,
// normalizes the slice, and then divides by a constant value.
__global__ void fused_instance_norm_divide_kernel(const float* input, float* output, float divide_by, int N, int C, int H, int W) {
    // Each block processes one (N, C) slice (i.e., one channel of one image in the batch)
    int nc_idx = blockIdx.x;

    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the total number of spatial elements in one (H, W) slice
    long long spatial_elements_per_slice = (long long)H * W;

    // Calculate the starting index for the current (N, C) slice in the input tensor (NCHW format)
    long long input_slice_offset = (long long)n * C * spatial_elements_per_slice + (long long)c * spatial_elements_per_slice;

    // Dynamically allocated shared memory for reduction.
    // s_data[0...blockDim.x-1] will be used for reduction sums.
    // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
    extern __shared__ float s_data[];

    // --- Pass 1: Calculate sum for mean ---
    float thread_partial_sum = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        thread_partial_sum += input[input_slice_offset + i];
    }

    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory to get total sum
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float mean_val;
    // Only the first thread in the block calculates the final mean and stores it
    if (threadIdx.x == 0) {
        mean_val = s_data[0] / spatial_elements_per_slice;
        s_data[0] = mean_val; // Store the computed mean in shared memory for all threads to access
    }
    __syncthreads(); // Ensure the mean_val is available to all threads in the block
    mean_val = s_data[0]; // All threads read the mean from shared memory


    // --- Pass 2: Calculate sum of squared differences for variance ---
    float thread_partial_sum_sq_diff = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = input[input_slice_offset + i];
        thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
    }

    s_data[threadIdx.x] = thread_partial_sum_sq_diff; // Overwrite previous sum with sum_sq_diff
    __syncthreads(); // Ensure all partial sum_sq_diffs are written to shared memory

    // Perform parallel reduction in shared memory to get total sum of squared differences
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float std_dev_val;
    // Only the first thread in the block calculates the final std_dev and stores it
    if (threadIdx.x == 0) {
        float variance_val = s_data[0] / spatial_elements_per_slice;
        std_dev_val = sqrtf(variance_val);
        s_data[0] = std_dev_val; // Store the computed std_dev in shared memory for all threads to access
    }
    __syncthreads(); // Ensure the std_dev_val is available to all threads in the block
    std_dev_val = s_data[0]; // All threads read the std_dev from shared memory


    // --- Pass 3: Normalize and Divide ---
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = input[input_slice_offset + i];
        output[input_slice_offset + i] = ((val - mean_val) / std_dev_val) / divide_by;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_instance_norm_divide_hip(torch::Tensor input, float divide_by) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Output tensor will have the same shape as input and be on the same device
    torch::Tensor output = torch::empty_like(input);

    // Each block processes one (N, C) pair. So, num_blocks = N * C.
    int num_nc_pairs = N * C; 
    const int block_size = 256; 
    int num_blocks = num_nc_pairs; 

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    // It specifies the size of the shared memory array per block.
    fused_instance_norm_divide_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        divide_by,                   // Constant to divide by
        N, C, H, W                   // Dimensions passed to the kernel
    );

    return output;
}
"""

fused_instance_norm_divide = load_inline(
    name="fused_instance_norm_divide",
    cpp_sources=conv_instance_norm_divide_cpp_source,
    functions=["fused_instance_norm_divide_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Optimized model that performs a convolution, then a fused Instance Normalization and division by a constant using a custom HIP kernel."""
    def __init__(self, in_channels, out_channels, kernel_size, divide_by):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Store the division constant
        self.divide_by = divide_by
        # Store a reference to the fused HIP operation
        self.fused_instance_norm_divide_op = fused_instance_norm_divide

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for Instance Normalization and division
        # The divide_by constant is passed as a scalar argument to the kernel
        x = self.fused_instance_norm_divide_op.fused_instance_norm_divide_hip(x, self.divide_by)
        
        return x