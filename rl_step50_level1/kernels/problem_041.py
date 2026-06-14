import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

max_pooling_1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX
#include <cmath>   // For floorf

// Helper function to calculate output length for MaxPool1D
// This function is a direct translation of PyTorch's calculation for 1D pooling.
// Input shape: (N, C, L_in) -> Output shape: (N, C, L_out)
int calculate_output_length(int L_in, int kernel_size, int stride, int padding, int dilation) {
    // The formula for calculating the output length for 1D pooling is:
    // output_length = floor((input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
    // PyTorch uses floorf for this calculation.
    return static_cast<int>(std::floor(static_cast<float>(L_in + 2 * padding - dilation * (kernel_size - 1) - 1) / static_cast<float>(stride))) + 1;
}

__global__ void max_pooling_1d_kernel(
    const float* x,
    float* out,
    long* indices, // Can be nullptr if not returning indices
    int N,
    int C,
    int L_in,
    int L_out,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool return_indices_flag)
{
    // Calculate global index for the current output element
    int global_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if global_idx is within the total number of output elements
    if (global_idx < N * C * L_out) {
        // Map global_idx to (n, c, l_out) coordinates
        int n = global_idx / (C * L_out); // Batch dimension
        int c = (global_idx / L_out) % C; // Channel dimension
        int l_out = global_idx % L_out;   // Output sequence length dimension

        float max_val = -FLT_MAX; // Initialize with a very small float value
        long max_idx_in_input = -1; // Initialize index for the max value in the input window

        // Calculate the starting position in the input tensor for the current pooling window
        int l_start = l_out * stride - padding;

        // Iterate over the kernel elements for the current window
        for (int k = 0; k < kernel_size; ++k) {
            int current_l_in = l_start + k * dilation;

            // Check if the current input position is within the bounds of the input tensor
            if (current_l_in >= 0 && current_l_in < L_in) {
                // Calculate the flattened index for the input tensor
                float current_val = x[static_cast<long>(n) * C * L_in + static_cast<long>(c) * L_in + current_l_in];

                // Update max_val and max_idx_in_input if a larger value is found
                if (current_val > max_val) {
                    max_val = current_val;
                    max_idx_in_input = current_l_in;
                }
            }
        }

        // Store the maximum value in the output tensor
        out[static_cast<long>(n) * C * L_out + static_cast<long>(c) * L_out + l_out] = max_val;

        // If indices are requested, store the index of the maximum value
        if (return_indices_flag) {
            indices[static_cast<long>(n) * C * L_out + static_cast<long>(c) * L_out + l_out] = max_idx_in_input;
        }
    }
}

// C++ wrapper function for PyTorch that handles tensor creation and kernel launch
std::vector<torch::Tensor> max_pooling_1d_hip(
    torch::Tensor x,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool return_indices_flag)
{
    // Ensure input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get input dimensions
    int N = x.size(0); // batch_size
    int C = x.size(1); // num_features
    int L_in = x.size(2); // sequence_length

    // Calculate output length using the helper function
    int L_out = calculate_output_length(L_in, kernel_size, stride, padding, dilation);

    // Create output tensors
    auto out = torch::zeros({N, C, L_out}, x.options());
    auto indices = torch::zeros({N, C, L_out}, x.options().dtype(torch::kLong)); // Indices are long

    // Get raw pointers to tensor data
    const float* x_ptr = x.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    long* indices_ptr = indices.data_ptr<long>(); // Use long* for indices

    // Determine kernel launch parameters
    const int block_size = 256; // A common block size for GPUs
    const int total_output_elements = N * C * L_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    max_pooling_1d_kernel<<<num_blocks, block_size>>>(
        x_ptr,
        out_ptr,
        return_indices_flag ? indices_ptr : nullptr, // Pass nullptr if not returning indices
        N,
        C,
        L_in,
        L_out,
        kernel_size,
        stride,
        padding,
        dilation,
        return_indices_flag
    );

    // Return results as a vector of tensors
    if (return_indices_flag) {
        return {out, indices};
    } else {
        return {out};
    }
}
"""

max_pooling_1d = load_inline(
    name="max_pooling_1d",
    cpp_sources=max_pooling_1d_cpp_source,
    functions=["max_pooling_1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super().__init__()
        self.kernel_size = kernel_size
        # If stride is None, it defaults to kernel_size as per PyTorch MaxPool1d behavior
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.max_pooling_1d = max_pooling_1d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for Max Pooling 1D
        # The kernel returns a vector of tensors: [output, indices] if return_indices is True,
        # or just [output] if return_indices is False.
        results = self.max_pooling_1d.max_pooling_1d_hip(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.return_indices
        )
        
        # If indices are requested, the kernel returns two tensors. We return them as a tuple.
        if self.return_indices:
            return results[0], results[1] # (output, indices)
        else:
            return results[0] # Only output