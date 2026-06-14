import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

batch_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for Batch Normalization forward pass.
// This kernel computes the mean and variance for each channel across the spatial and batch dimensions,
// then normalizes the input tensor using these statistics, and finally scales and shifts the normalized
// output using the gamma and beta parameters.
__global__ void fused_batch_norm_kernel(
    const float* x,     // Input tensor data (N, C, H, W)
    const float* gamma,  // Scale parameters (C)
    const float* beta,   // Shift parameters (C)
    float* out,         // Output tensor data (N, C, H, W)
    float* running_mean,// Running mean (C)
    float* running_var, // Running variance (C)
    float* save_mean,   // Saved mean for backprop (C)
    float* save_var,    // Saved variance for backprop (C)
    float eps,          // Epsilon for numerical stability
    int N,              // Batch size
    int C,              // Number of channels
    int H,              // Height
    int W,              // Width
    bool train          // Training mode flag
) {
    // Each block processes one channel
    int c_idx = blockIdx.x;

    if (c_idx < C) {
        // Calculate total spatial elements per channel
        long long spatial_elements_per_channel = (long long)H * W;

        // Calculate total elements per channel
        long long total_elements_per_channel = (long long)N * spatial_elements_per_channel;

        // Calculate the starting index for the current channel in the input tensor
        long long x_channel_offset = (long long)c_idx * total_elements_per_channel;

        // Calculate the starting index for the current channel in the output tensor
        long long out_channel_offset = (long long)c_idx * total_elements_per_channel;

        // --- Pass 1: Compute mean for the current channel ---
        float thread_partial_mean = 0.0f;
        for (long long i = threadIdx.x; i < total_elements_per_channel; i += blockDim.x) {
            thread_partial_mean += x[x_channel_offset + i];
        }

        // Use shared memory for reduction within the block
        extern __shared__ float s_data[];
        s_data[threadIdx.x] = thread_partial_mean;
        __syncthreads();

        // Perform parallel reduction in shared memory to get the total mean for the channel
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float mean_val;
        // Only the first thread in the block calculates the final mean and stores it
        if (threadIdx.x == 0) {
            mean_val = s_data[0] / total_elements_per_channel;
            // Store the mean for the current channel
            if (train) {
                save_mean[c_idx] = mean_val;
            }
            running_mean[c_idx] = 0.99 * running_mean[c_idx] + 0.01 * mean_val;
        }
        __syncthreads(); // Ensure all threads have the final mean_val

        // --- Pass 2: Compute variance for the current channel ---
        float thread_partial_var = 0.0f;
        for (long long i = threadIdx.x; i < total_elements_per_channel; i += blockDim.x) {
            float val = x[x_channel_offset + i];
            thread_partial_var += (val - mean_val) * (val - mean_val);
        }

        s_data[threadIdx.x] = thread_partial_var; // Store in shared memory
        __syncthreads(); // Ensure all partial variances are written to shared memory

        // Perform parallel reduction in shared memory to get the total variance for the channel
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float var_val;
        // Only the first thread in the block calculates the final variance and stores it
        if (threadIdx.x == 0) {
            var_val = s_data[0] / total_elements_per_channel;
            // Store the variance for the current channel
            if (train) {
                save_var[c_idx] = var_val;
            }
            running_var[c_idx] = 0.99 * running_var[c_idx] + 0.01 * var_val;
        }
        __syncthreads(); // Ensure all threads have the final var_val

        // --- Pass 3: Normalize, Scale, and Shift for the current channel ---
        float gamma_val = gamma[c_idx];
        float beta_val = beta[c_idx];
        float inv_std = 1.0f / sqrtf(var_val + eps);

        for (long long i = threadIdx.x; i < total_elements_per_channel; i += blockDim.x) {
            float val = x[x_channel_offset + i];
            out[out_channel_offset + i] = gamma_val * (val - mean_val) * inv_std + beta_val;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_batch_norm_hip(
    torch::Tensor x,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor save_mean,
    torch::Tensor save_var,
    float eps,
    bool train
) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();
    running_mean = running_mean.contiguous();
    running_var = running_var.contiguous();
    save_mean = save_mean.contiguous();
    save_var = save_var.contiguous();

    // Get dimensions from the input tensor
    int N = x.size(0);
    int C = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    // Create an empty output tensor on the same device and with the same data type as input 'x'
    auto out = torch::empty_like(x);

    // Get raw data pointers for kernel launch
    const float* x_ptr = x.data_ptr<float>();
    const float* gamma_ptr = gamma.data_ptr<float>();
    const float* beta_ptr = beta.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    float* running_mean_ptr = running_mean.data_ptr<float>();
    float* running_var_ptr = running_var.data_ptr<float>();
    float* save_mean_ptr = save_mean.data_ptr<float>();
    float* save_var_ptr = save_var.data_ptr<float>();

    // Each block processes one channel. So, num_blocks = C.
    int num_blocks = C;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    size_t shared_mem_bytes = block_size * sizeof(float); // For reduction array

    // Launch the HIP kernel
    // The gridDim.x is C, and each block has block_size threads.
    // shared_mem_bytes is passed to allocate shared memory for reduction.
    fused_batch_norm_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x_ptr, gamma_ptr, beta_ptr, out_ptr,
        running_mean_ptr, running_var_ptr, save_mean_ptr, save_var_ptr,
        eps, N, C, H, W, train
    );

    return out;
}
"""

fused_batch_norm = load_inline(
    name="fused_batch_norm",
    cpp_sources=batch_norm_cpp_source,
    functions=["fused_batch_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs Batch Normalization using a custom HIP kernel.
    """
    def __init__(self, num_features: int):
        """
        Initializes the BatchNorm layer and its parameters.
        The parameters (gamma, beta, running_mean, running_var) are moved to the GPU.

        Args:
            num_features (int): Number of features in the input tensor.
        """
        super(ModelNew, self).__init__()
        # Initialize BatchNorm2d to get the parameters and then move them to the GPU
        self.bn = nn.BatchNorm2d(num_features=num_features).cuda()
        
        # Store the parameters and running statistics as member variables of the custom module
        self.gamma = self.bn.weight
        self.beta = self.bn.bias
        self.running_mean = self.bn.running_mean
        self.running_var = self.bn.running_var
        self.eps = self.bn.eps
        
        # Initialize save_mean and save_var tensors for the kernel
        # These are used to store the mean and variance during training
        # They have the same shape as running_mean and running_var
        self.save_mean = torch.empty_like(self.running_mean)
        self.save_var = torch.empty_like(self.running_var)
        
        # Store a reference to the fused HIP operation
        self.fused_batch_norm_op = fused_batch_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies fused Batch Normalization to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

        Returns:
            torch.Tensor: Output tensor with Batch Normalization applied, same shape as input.
        """
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Call the fused HIP kernel for Batch Normalization
        # The 'train' flag is set to True for training mode, which saves mean and variance.
        # For inference, 'train' would be False, and running_mean/running_var would be used.
        out = self.fused_batch_norm_op.fused_batch_norm_hip(
            x, self.gamma, self.beta, self.running_mean, self.running_var,
            self.save_mean, self.save_var, self.eps, train=True
        )
        
        return out

batch_size = 64
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2)
    return [x]

def get_init_inputs():
    return [features]