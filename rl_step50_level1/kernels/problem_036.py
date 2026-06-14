import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

rms_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

__global__ void rms_norm_kernel(const float* x_ptr, float* out_ptr, float eps, int batch_size, int num_features, int dim1, int dim2) {
    int batch_idx = blockIdx.x;
    int feature_idx = blockIdx.y;

    if (batch_idx < batch_size && feature_idx < num_features) {
        // Calculate the total number of elements for one (batch, feature) slice
        long long slice_size = (long long)dim1 * dim2;

        // Calculate the starting index for the current (batch, feature) slice
        long long start_idx = (long long)batch_idx * num_features * slice_size + (long long)feature_idx * slice_size;

        // Dynamically allocated shared memory for reduction.
        // s_data[0...blockDim.x-1] will be used for reduction sums.
        extern __shared__ float s_data[];

        // Each thread calculates a partial sum of squares for its assigned elements.
        float thread_partial_sum_sq = 0.0f;
        for (long long i = start_idx + threadIdx.x; i < start_idx + slice_size; i += blockDim.x) {
            float val = x_ptr[i];
            thread_partial_sum_sq += val * val;
        }

        // Store the thread's partial sum in shared memory.
        s_data[threadIdx.x] = thread_partial_sum_sq;
        __syncthreads();

        // Perform parallel reduction in shared memory.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Only the first thread in the block calculates the final RMS and writes the output.
        if (threadIdx.x == 0) {
            float total_sum_sq = s_data[0];
            float rms_val = sqrtf(total_sum_sq / slice_size + eps);

            // Write the output for the entire slice.
            // Since we're normalizing along the feature dimension, each element in the slice
            // will be divided by the same rms_val.
            for (long long i = 0; i < slice_size; ++i) {
                out_ptr[start_idx + i] = x_ptr[start_idx + i] / rms_val;
            }
        }
    }
}

torch::Tensor rms_norm_hip(torch::Tensor x, float eps) {
    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get dimensions of the input tensor.
    // Expected shape: (batch_size, num_features, dim1, dim2)
    int batch_size = x.size(0);
    int num_features = x.size(1);
    int dim1 = x.size(2);
    int dim2 = x.size(3);

    // Create an output tensor with the same shape and data type as the input.
    auto out = torch::empty_like(x);

    // Calculate kernel launch parameters.
    // Each block processes one (batch, feature) pair.
    dim3 block_size(256); // A common block size, must be a power of 2 for reduction.
    dim3 grid_size(batch_size, num_features);

    // Dynamically allocated shared memory size per block for the reduction array.
    // It needs to be block_size.x * sizeof(float).
    size_t shared_mem_bytes = block_size.x * sizeof(float);

    // Launch the HIP kernel.
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    rms_norm_kernel<<<grid_size, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        eps,
        batch_size,
        num_features,
        dim1,
        dim2
    );

    return out;
}
"""

rms_norm = load_inline(
    name="rms_norm",
    cpp_sources=rms_norm_cpp_source,
    functions=["rms_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs RMS Normalization using a custom HIP kernel."""
    def __init__(self, num_features: int, eps: float = 1e-5):
        """
        Initializes the RMSNorm layer.

        Args:
            num_features (int): Number of features in the input tensor.
            eps (float, optional): A small value added to the denominator to avoid division by zero. Defaults to 1e-5.
        """
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.rms_norm = rms_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies RMS Normalization to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features, *).

        Returns:
            torch.Tensor: Output tensor with RMS Normalization applied, same shape as input.
        """
        # The custom kernel expects a 4D tensor (batch, features, dim1, dim2).
        # If the input is more than 4D, we need to flatten the spatial dimensions (dim1, dim2).
        # For a typical 3D input (batch, features, seq_len), we can consider seq_len as dim1*dim2.
        # If the input is exactly 4D, dim1 and dim2 are as provided.
        # If the input is more than 4D, we flatten the spatial dimensions.
        if x.dim() == 4:
            dim1 = x.size(2)
            dim2 = x.size(3)
        else:
            # For inputs with more than 4 dimensions, we flatten the spatial dimensions.
            # The total number of elements per (batch, feature) slice remains the same.
            dim1 = x.size(2) * x.size(3) // x.size(4)
            dim2 = x.size(4)

        # Call the custom HIP kernel for RMS normalization.
        # The kernel expects a 4D tensor (batch, features, dim1, dim2).
        # If the input is already 4D, it's passed as is.
        # If the input is more than 4D, it's reshaped to (batch, features, dim1, dim2).
        if x.dim() == 4:
            return self.rms_norm.rms_norm_hip(x, self.eps)
        else:
            # Reshape the input tensor to (batch, features, dim1, dim2) for the kernel.
            # The original shape is (batch, features, *), and we flatten the spatial dimensions.
            x_reshaped = x.view(x.size(0), x.size(1), dim1, dim2)
            # Apply the kernel
            normalized_reshaped = self.rms_norm.rms_norm_hip(x_reshaped, self.eps)
            # If needed, reshape back to the original input shape (e.g., (batch, features, seq_len))
            # For this specific problem, the output shape should match the input shape.
            return normalized_reshaped.view_as(x)

batch_size = 112
features = 64
dim1 = 512
dim2 = 512

def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2)
    return [x]

def get_init_inputs():
    return [features]