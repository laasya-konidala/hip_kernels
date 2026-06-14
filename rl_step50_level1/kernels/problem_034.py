import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

instance_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void instance_norm_kernel(const float* x_ptr, float* out_ptr,
                                     float* mean_out_ptr, float* var_out_ptr,
                                     int N, int C, int H, int W, float epsilon) {
    // Each block processes one (N, C) slice (i.e., one channel of one image in the batch)
    int nc_idx = blockIdx.x;

    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the total number of spatial elements in one (H, W) slice
    long long spatial_elements_per_slice = (long long)H * W;

    // Calculate the starting index for the current (N, C) slice in the input tensor
    long long input_slice_offset = (long long)n * C * spatial_elements_per_slice + (long long)c * spatial_elements_per_slice;

    // Dynamically allocated shared memory for reduction.
    // s_data[0...blockDim.x-1] will be used for reduction sums.
    // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
    extern __shared__ float s_data[];

    // --- Pass 1: Calculate sum for mean ---
    float thread_partial_sum = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        thread_partial_sum += x_ptr[input_slice_offset + i];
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
    // Only the first thread in the block calculates the final mean and writes it to global memory
    if (threadIdx.x == 0) {
        mean_val = s_data[0] / spatial_elements_per_slice;
        mean_out_ptr[nc_idx] = mean_val;
    }
    __syncthreads(); // Ensure the mean_val is available to all threads in the block

    // --- Pass 2: Calculate sum of squared differences for variance ---
    float thread_partial_sum_sq_diff = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = x_ptr[input_slice_offset + i];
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

    float var_val;
    // Only the first thread in the block calculates the final variance and writes it to global memory
    if (threadIdx.x == 0) {
        var_val = s_data[0] / spatial_elements_per_slice;
        var_out_ptr[nc_idx] = var_val;
    }
    __syncthreads(); // Ensure the var_val is available to all threads in the block

    // --- Pass 3: Normalize the input data using calculated mean and variance ---
    float std_dev_val = sqrtf(var_val + epsilon);
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        out_ptr[input_slice_offset + i] = (x_ptr[input_slice_offset + i] - mean_val) / std_dev_val;
    }
}

torch::Tensor instance_norm_hip(torch::Tensor x, float epsilon) {
    // Ensure input tensor is on CUDA and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get dimensions of the input tensor
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    // Output tensors will have the same shape as input
    auto out = torch::zeros_like(x);
    auto mean_out = torch::zeros({N, C}, x.options());
    auto var_out = torch::zeros({N, C}, x.options());

    // Each block processes one (N, C) pair. So, num_blocks = N * C.
    int num_nc_pairs = N * C;
    const int block_size = 256; 
    int num_blocks = num_nc_pairs;

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    instance_norm_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),     // Input data pointer
        out.data_ptr<float>(),    // Output data pointer
        mean_out.data_ptr<float>(), // Mean output pointer (N, C)
        var_out.data_ptr<float>(),  // Variance output pointer (N, C)
        N, C, H, W,               // Dimensions passed to the kernel
        epsilon                   // Epsilon value for InstanceNorm
    );

    return out;
}
"""

instance_norm = load_inline(
    name="instance_norm",
    cpp_sources=instance_norm_cpp_source,
    functions=["instance_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.epsilon = 1e-5 # Default epsilon for InstanceNorm2d
        self.instance_norm = instance_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.instance_norm.instance_norm_hip(x, self.epsilon)

batch_size = 112  # heavier workload
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2).cuda() # Ensure inputs are on GPU
    return [x]

def get_init_inputs():
    return [features]