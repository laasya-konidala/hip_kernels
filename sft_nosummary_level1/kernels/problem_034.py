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

__global__ void instance_norm_kernel(
    const float* x_ptr, float* out_ptr,
    float* mean_out_ptr, float* var_out_ptr,
    int N, int C, int H, int W, float epsilon) {

    // Each block processes one (N, C) slice
    int nc_idx = blockIdx.x;

    if (nc_idx >= N * C) {
        return;
    }

    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the total number of elements per (N, C) slice
    long long spatial_elements_per_slice = (long long)H * W;

    // Dynamically allocated shared memory for reduction
    extern __shared__ float s_data[];

    // --- Pass 1: Calculate sum for mean ---
    float thread_partial_sum = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        long long global_idx = n * C * spatial_elements_per_slice + c * spatial_elements_per_slice + i;
        thread_partial_sum += x_ptr[global_idx];
    }

    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads();

    // Perform parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float mean_val;
    if (threadIdx.x == 0) {
        mean_val = s_data[0] / spatial_elements_per_slice;
        mean_out_ptr[nc_idx] = mean_val;
    }
    __syncthreads(); // Ensure mean_val is available to all threads in the block
    mean_val = mean_out_ptr[nc_idx]; // Read from global memory

    // --- Pass 2: Calculate sum of squared differences for variance ---
    float thread_partial_sum_sq_diff = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        long long global_idx = n * C * spatial_elements_per_slice + c * spatial_elements_per_slice + i;
        float val = x_ptr[global_idx];
        thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
    }

    s_data[threadIdx.x] = thread_partial_sum_sq_diff;
    __syncthreads();

    // Perform parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float var_val;
    if (threadIdx.x == 0) {
        var_val = s_data[0] / spatial_elements_per_slice;
        var_out_ptr[nc_idx] = var_val;
    }
    __syncthreads(); // Ensure var_val is available to all threads in the block
    var_val = var_out_ptr[nc_idx]; // Read from global memory

    // --- Pass 3: Normalize ---
    float std_dev_val = sqrtf(var_val + epsilon);
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        long long global_idx = n * C * spatial_elements_per_slice + c * spatial_elements_per_slice + i;
        float val = x_ptr[global_idx];
        out_ptr[global_idx] = (val - mean_val) / std_dev_val;
    }
}

torch::Tensor instance_norm_hip(torch::Tensor x, float epsilon) {
    // Input validation
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(x.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");

    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    auto out = torch::empty_like(x);
    auto mean_out = torch::empty({N, C}, x.options());
    auto var_out = torch::empty({N, C}, x.options());

    // Each block processes one (N, C) pair
    int NC_pairs = N * C;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = NC_pairs;

    // Dynamically allocated shared memory size for reduction
    size_t shared_mem_bytes = block_size * sizeof(float);

    hipLaunchKernelGGL(instance_norm_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       shared_mem_bytes,
                       0, // stream 0 (default stream)
                       x.data_ptr<float>(),
                       out.data_ptr<float>(),
                       mean_out.data_ptr<float>(),
                       var_out.data_ptr<float>(),
                       N, C, H, W, epsilon);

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
        self.epsilon = 1e-5 # Default epsilon for nn.InstanceNorm2d
        self.instance_norm = instance_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.instance_norm.instance_norm_hip(x, self.epsilon)