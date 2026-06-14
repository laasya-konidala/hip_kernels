import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_batch_norm_subtract_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for Batch Normalization and element-wise subtraction of mean.
// It processes 3D spatial slices (D, H, W) for each (N, C) element.
// For each (N, C) element, it calculates the mean over (D, H, W),
// normalizes the values using pre-computed mean and variance (from BatchNorm),
// and then subtracts this calculated mean from the normalized values.
__global__ void fused_batch_norm_subtract_kernel(
    const float* input,
    const float* running_mean,
    const float* running_var,
    const float* gamma, // learnable weight of BatchNorm
    const float* beta,  // learnable bias of BatchNorm
    float* output,
    int N, int C, int D, int H, int W,
    float epsilon) {

    // Each block processes one (N, C) slice
    int nc_idx = blockIdx.x;

    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the total number of spatial elements in one (D, H, W) slice
    long long spatial_elements_per_slice = (long long)D * H * W;

    // Calculate the starting index for the current (N, C) slice in the input tensor
    long long input_slice_offset = (long long)n * C * spatial_elements_per_slice + (long long)c * spatial_elements_per_slice;

    // Calculate the mean over the (D, H, W) dimensions for the current (N, C) slice
    // This is a reduction over spatial_elements_per_slice elements.
    // For simplicity and performance, we use a parallel reduction strategy.
    // Each thread calculates a partial sum, then these partial sums are combined.
    // This is a common pattern for HIP reductions, but for very large D*H*W,
    // a more sophisticated reduction (e.g., using shared memory) might be needed
    // to ensure correctness and performance, especially if the gridDim.x is not a power of 2.
    float thread_partial_sum = 0.0f;
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        thread_partial_sum += input[input_slice_offset + i];
    }

    // Use shared memory for reduction within the block.
    // The size of this shared memory array is passed via the kernel launch configuration.
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory to get the total sum for the slice.
    // This reduction assumes blockDim.x is a power of 2 for optimal performance.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    // Only the first thread in the block calculates the final mean and stores it
    float mean_val;
    if (threadIdx.x == 0) {
        mean_val = s_data[0] / spatial_elements_per_slice;
        // Store the calculated mean in the running_mean location (for potential external access)
        running_mean[nc_idx] = mean_val;
    }
    __syncthreads(); // Ensure the mean_val is available to all threads in the block

    // All threads now have access to mean_val and can proceed with normalization and subtraction
    float inv_std_val = rsqrtf(running_var[nc_idx] + epsilon);

    // Each thread processes multiple elements for the current (N, C) slice
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = input[input_slice_offset + i];
        
        // Batch Normalization: (val - mean) / sqrt(variance + epsilon)
        // The mean and variance are per-channel (N, C) statistics.
        float normalized_val = (val - mean_val) * inv_std_val;
        
        // Element-wise subtraction: Subtract the mean_val (calculated above) from the normalized value
        // This effectively centers the normalized data around 0 for the current (N, C) slice.
        output[input_slice_offset + i] = normalized_val - mean_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_batch_norm_subtract_hip(
    torch::Tensor input,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float epsilon) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    running_mean = running_mean.contiguous();
    running_var = running_var.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    // Get dimensions of the input tensor
    // Expected shape: (N, C, D, H, W)
    TORCH_CHECK(input.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty_like(input);

    // Each block processes one (N, C) pair. So, the number of blocks equals N * C.
    int num_nc_pairs = N * C;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    int num_blocks = num_nc_pairs;

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory
    fused_batch_norm_subtract_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W,
        epsilon
    );

    return output;
}
"""

fused_batch_norm_subtract = load_inline(
    name="fused_batch_norm_subtract",
    cpp_sources=conv_transpose_batch_norm_subtract_cpp_source,
    functions=["fused_batch_norm_subtract_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=bias).cuda()
        
        # Initialize Batch Normalization and move it to the GPU
        # We need to access its running_mean, running_var, weight (gamma), and bias (beta)
        self.batch_norm = nn.BatchNorm3d(out_channels).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_batch_norm_subtract

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for Batch Normalization and subtraction of mean.
        # The running_mean and running_var are part of the BatchNorm state.
        # gamma and beta are the learnable parameters of BatchNorm.
        # The epsilon is a small constant added to the variance to avoid division by zero.
        # For PyTorch's BatchNorm, the default epsilon is 1e-5.
        x = self.fused_op.fused_batch_norm_subtract_hip(
            x,
            self.batch_norm.running_mean,
            self.batch_norm.running_var,
            self.batch_norm.weight,
            self.batch_norm.bias,
            self.batch_norm.eps
        )
        
        return x