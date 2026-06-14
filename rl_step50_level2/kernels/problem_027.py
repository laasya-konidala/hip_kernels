import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# --- Custom HIP Kernel for Hardswish ---
hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

__global__ void hardswish_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        // Hardswish(x) = x * min(max(x + 3, 0), 6) / 6
        // This is a piecewise function that can be optimized for specific ranges.
        // For x in [-3, 3], the multiplier (min(max(x+3, 0), 6)/6) will be between 0 and 1.
        // For x < -3, the result is 0.
        // For x > 3, the result is x.
        // A direct implementation:
        float y = val * fminf(fmaxf(val + 3.0f, 0.0f), 6.0f) / 6.0f;
        out[idx] = y;
    }
}

torch::Tensor hardswish_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hardswish_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

hardswish_hip_module = load_inline(
    name="hardswish_hip_module",
    cpp_sources=hardswish_cpp_source,
    functions=["hardswish_hip"],
    verbose=True,
)

# --- Custom HIP Kernel for Mean Pooling across D, H, W dimensions ---
# This kernel takes a (B, C, D, H, W) tensor and produces a (B, C) tensor.
# It calculates the mean across D, H, W for each (B, C) slice.
mean_pooling_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void mean_pooling_dhw_kernel(const float* x, float* out, int B, int C, int D, int H, int W) {
    // Each block processes one (B, C) slice
    int bc_idx = blockIdx.x;

    // Calculate B and C indices for the current slice
    int b = bc_idx / C;
    int c = bc_idx % C;

    // Calculate the total number of elements in one (D, H, W) spatial slice
    long long spatial_elements_per_slice = (long long)D * H * W;

    // Calculate the starting index for the current (B, C) slice in the input tensor
    // The input tensor is (B, C, D, H, W), so the stride for C is D*H*W
    long long input_slice_offset = (long long)b * C * spatial_elements_per_slice + (long long)c * spatial_elements_per_slice;

    // Use shared memory for reduction within the block
    // The size of shared memory is passed dynamically during kernel launch
    extern __shared__ float s_data[];

    float thread_partial_sum = 0.0f;
    // Each thread processes multiple elements from the current (B, C) slice
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        thread_partial_sum += x[input_slice_offset + i];
    }

    // Store the thread's partial sum in shared memory
    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads();

    // Perform parallel reduction in shared memory
    // This loop assumes blockDim.x is a power of 2 for optimal performance
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Only the first thread in the block writes the final result
    if (threadIdx.x == 0) {
        float total_sum_for_slice = s_data[0];
        float mean_val = total_sum_for_slice / spatial_elements_per_slice;
        
        // The output tensor is (B, C), so the index for the current mean is simply b * C + c
        long long output_idx = (long long)b * C + c;
        out[output_idx] = mean_val;
    }
}

torch::Tensor mean_pooling_dhw_hip(torch::Tensor x) {
    // Input tensor is (B, C, D, H, W)
    int B = x.size(0);
    int C = x.size(1);
    int D = x.size(2);
    int H = x.size(3);
    int W = x.size(4);

    // Output tensor will be (B, C)
    auto out = torch::zeros({B, C}, x.options());

    // Each block processes one (B, C) pair
    int num_bc_pairs = B * C;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    const int num_blocks = num_bc_pairs; // One block per (B, C) slice

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory
    mean_pooling_dhw_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C, D, H, W
    );

    return out;
}
"""

mean_pooling_hip_module = load_inline(
    name="mean_pooling_hip_module",
    cpp_sources=mean_pooling_cpp_source,
    functions=["mean_pooling_dhw_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs:
    1. Conv3D (PyTorch's optimized implementation)
    2. Hardswish activation (custom HIP kernel)
    3. GroupNorm (PyTorch's optimized implementation)
    4. Mean pooling across spatial dimensions (custom HIP kernel)
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups=4, bias=True):
        super(ModelNew, self).__init__()
        # Initialize PyTorch layers and move them to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, bias=bias).cuda()
        self.group_norm = nn.GroupNorm(num_groups, out_channels).cuda()
        
        # Store references to the custom HIP functions
        self.hardswish_op = hardswish_hip_module.hardswish_hip
        self.mean_pooling_dhw_op = mean_pooling_hip_module.mean_pooling_dhw_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Convolution (PyTorch's optimized implementation)
        x = self.conv(x) # Output shape: (B, C, D, H, W)

        # 2. Hardswish activation (custom HIP kernel)
        x = self.hardswish_op(x) # Output shape: (B, C, D, H, W)

        # 3. Group Normalization (PyTorch's optimized implementation)
        x = self.group_norm(x) # Output shape: (B, C, D, H, W)

        # 4. Mean pooling across spatial dimensions (custom HIP kernel)
        # The custom kernel expects a (B, C, D, H, W) tensor and produces a (B, C) tensor.
        x = self.mean_pooling_dhw_op(x) # Output shape: (B, C)
        
        return x