import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

layer_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

// Fused kernel for calculating mean and variance over the last two dimensions (C, H, W)
// for each (N, D) slice, and then applying layer normalization.
// Input tensor is N, D, C, H, W.
// Output tensor will have the same shape as input.
__global__ void fused_layer_norm_kernel(const float* x_ptr, float* out_ptr,
                                       const float* gamma_ptr, const float* beta_ptr,
                                       float* mean_out_ptr, float* var_out_ptr,
                                       int N, int D, int C, int H, int W, float epsilon) {
    // Each block processes one (N, D) slice
    int nd_idx = blockIdx.x;

    // Calculate N and D indices for the current slice
    int n = nd_idx / D;
    int d = nd_idx % D;

    // Calculate the total number of elements in one (C, H, W) spatial slice
    long long spatial_elements_per_slice = (long long)C * H * W;

    // Calculate the starting index for the current (N, D) slice in the input tensor
    // NCHW format: n * (D * C * H * W) + d * (C * H * W)
    long long input_slice_offset = (long long)n * D * spatial_elements_per_slice + (long long)d * spatial_elements_per_slice;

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
    __syncthreads();

    // Perform parallel reduction in shared memory to get total sum for the current (N, D) slice.
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float mean_val;
    // Only the first thread in the block calculates the final mean and stores it.
    if (threadIdx.x == 0) {
        mean_val = s_data[0] / spatial_elements_per_slice;
        // Store the calculated mean in the output tensor if mean_out_ptr is provided
        if (mean_out_ptr) {
            mean_out_ptr[nd_idx] = mean_val;
        }
    }
    __syncthreads(); // Ensure all threads have the final mean_val

    // --- Pass 2: Calculate sum of squared differences for variance ---
    float thread_partial_sum_sq_diff = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = x_ptr[input_slice_offset + i];
        thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
    }

    s_data[threadIdx.x] = thread_partial_sum_sq_diff; // Overwrite previous sum with sum_sq_diff
    __syncthreads();

    // Perform parallel reduction in shared memory to get total sum of squared differences.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    float var_val;
    // Only the first thread in the block calculates the final variance and stores it.
    if (threadIdx.x == 0) {
        var_val = s_data[0] / spatial_elements_per_slice;
        // Store the calculated variance in the output tensor if var_out_ptr is provided
        if (var_out_ptr) {
            var_out_ptr[nd_idx] = var_val;
        }
        // Ensure non-negative variance (numerical stability)
        if (var_val < 0.0f) var_val = 0.0f;
    }
    __syncthreads(); // Ensure all threads have the final var_val

    // --- Pass 3: Apply normalization and affine transformation ---
    float std_dev_val = sqrtf(var_val + epsilon);
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float x_val = x_ptr[input_slice_offset + i];
        float normalized_val = (x_val - mean_val) / std_dev_val;
        // Apply affine transformation: gamma * normalized_val + beta
        out_ptr[input_slice_offset + i] = gamma_ptr[i % spatial_elements_per_slice] * normalized_val + beta_ptr[i % spatial_elements_per_slice];
    }
}

// Python binding function for PyTorch that launches the HIP kernel
torch::Tensor fused_layer_norm_hip(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta,
                                   float epsilon, torch::Tensor mean_out, torch::Tensor var_out) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();
    mean_out = mean_out.contiguous();
    var_out = var_out.contiguous();

    // Get dimensions of the input tensor
    // Input tensor is N, D, C, H, W
    int N = x.size(0);
    int D = x.size(1);
    int C = x.size(2);
    int H = x.size(3);
    int W = x.size(4);

    // Output tensor will have the same shape as input
    auto out = torch::empty_like(x);

    // Each block processes one (N, D) pair. So, num_blocks = N * D.
    int num_nd_pairs = N * D;
    const int block_size = 256; 
    int num_blocks = num_nd_pairs;

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    // It must be passed as the third argument to the kernel launch.
    fused_layer_norm_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),     // Input data pointer
        out.data_ptr<float>(),    // Output data pointer
        gamma.data_ptr<float>(),  // Gamma (weight) pointer
        beta.data_ptr<float>(),   // Beta (bias) pointer
        mean_out.data_ptr<float>(), // Mean output pointer (can be nullptr if not needed)
        var_out.data_ptr<float>(),  // Variance output pointer (can be nullptr if not needed)
        N, D, C, H, W,           // Dimensions passed to the kernel
        epsilon                  // Epsilon value for variance
    );

    return out;
}
"""

fused_layer_norm = load_inline(
    name="fused_layer_norm",
    cpp_sources=layer_norm_cpp_source,
    functions=["fused_layer_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super(ModelNew, self).__init__()
        # Store the normalized_shape for potential use in forward pass
        self.normalized_shape = normalized_shape
        # Initialize gamma and beta parameters for affine transformation
        # These are typically learned parameters in a real model
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))
        # Store the epsilon value for variance calculation (a common default)
        self.epsilon = 1e-5
        # Store a reference to the fused HIP operation
        self.fused_layer_norm_op = fused_layer_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the CUDA device before calling the kernel
        if not x.is_cuda:
            x = x.cuda()
        # The gamma and beta parameters are also moved to the CUDA device if not already
        if not self.gamma.is_cuda:
            self.gamma = self.gamma.cuda()
        if not self.beta.is_cuda:
            self.beta = self.beta.cuda()

        # Create empty tensors for mean and variance outputs if needed
        # For this fused kernel, we don't need separate mean and var outputs,
        # but we pass empty tensors to match the function signature.
        # In a production setting, you might want to return these or use them for other purposes.
        mean_out = torch.empty(x.size(0), x.size(1), device=x.device)
        var_out = torch.empty(x.size(0), x.size(1), device=x.device)

        # Call the fused HIP kernel for layer normalization
        # The mean_out and var_out tensors are passed but their data pointers are checked for nullptr in the kernel
        return self.fused_layer_norm_op.fused_layer_norm_hip(x, self.gamma, self.beta, self.epsilon, mean_out, var_out)

batch_size = 16
features = 64
dim1 = 256
dim2 = 256

def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2)
    return [x]

def get_init_inputs():
    return [(features, dim1, dim2)]