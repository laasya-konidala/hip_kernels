import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_min_tanh_tanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fminf, tanhf

__global__ void conv2d_min_tanh_tanh_kernel(const float* input, float* output,
                                            int N, int C_in, int H_in, int W_in,
                                            int C_out, int H_out, int W_out) {
    // Each thread processes one (N, H_out, W_out) coordinate.
    // This means each thread computes the minimum, then two tanhs for a single spatial location
    // across all output channels.
    long long total_output_elements = (long long)N * H_out * W_out;
    long long idx_output = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx_output < total_output_elements) {
        // Decompose idx_output into (n, h_out, w_out)
        long long current_idx_output = idx_output;
        int n = current_idx_output / ((long long)H_out * W_out);
        current_idx_output %= ((long long)H_out * W_out);
        int h_out = current_idx_output / W_out;
        int w_out = current_idx_output % W_out;

        // Stride for moving to the next channel in the output tensor
        long long output_channel_stride = (long long)H_out * W_out;

        // Loop through output channels (C_out)
        for (int c_out = 0; c_out < C_out; ++c_out) {
            // Calculate the minimum value for the current output channel
            // This corresponds to torch.min(x, dim=1, keepdim=True)[0]
            // where x is the input to this kernel (output of conv).
            // The minimum is taken along the channel dimension (C_in).
            float current_min_val = input[idx_output] + 1e4f; // Initialize with a large positive value

            // Stride for moving to the next channel in the input tensor
            long long input_channel_stride = (long long)C_in * H_in * W_in;

            // Loop through input channels (C_in) to find the minimum
            for (int c_in = 0; c_in < C_in; ++c_in) {
                // Calculate the linear index for the current input channel
                long long input_idx = (long long)n * C_in * H_in * W_in +
                                     (long long)c_in * H_in * W_in +
                                     (long long)h_out * W_in +
                                     (long long)w_out;
                current_min_val = fminf(current_min_val, input[input_idx]);
            }

            // Apply two tanh activations sequentially
            float tanh_val1 = tanhf(current_min_val);
            float tanh_val2 = tanhf(tanh_val1);

            // Store the final result in the output tensor
            output[idx_output] = tanh_val2;
        }
    }
}

torch::Tensor conv2d_min_tanh_tanh_hip(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous().cuda();

    // Get dimensions from the input tensor
    // The input tensor is the output of a convolution, so it has shape (N, C_out, H_out, W_out)
    int N = input.size(0);
    int C_out = input.size(1);
    int H_out = input.size(2);
    int W_out = input.size(3);

    // Create an empty output tensor on the GPU with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // The minimum operation in the original PyTorch code is along dimension 1 (channels),
    // and it's followed by two tanh activations, all applied element-wise.
    // The custom kernel will perform this sequence of operations for each (N, H_out, W_out) location.

    // Each thread processes one (N, H_out, W_out) coordinate.
    long long total_output_elements = (long long)N * H_out * W_out;
    const int block_size = 256;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv2d_min_tanh_tanh_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data (output of conv)
        output.data_ptr<float>(),    // Pointer to output data
        N, C_out, H_out, W_out,      // Dimensions passed to the kernel
        C_out, H_out, W_out          // Dimensions for the inner loop (C_out, H_out, W_out)
    );

    return output;
}
"""

conv2d_min_tanh_tanh = load_inline(
    name="conv2d_min_tanh_tanh",
    cpp_sources=conv2d_min_tanh_tanh_cpp_source,
    functions=["conv2d_min_tanh_tanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a convolution, then a custom HIP kernel for
    minimum operation along channels, followed by two Tanh activations."""
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Store the loaded inline extension for the custom kernel
        self.conv2d_min_tanh_tanh = conv2d_min_tanh_tanh

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the custom HIP kernel for the minimum, Tanh, and Tanh operations
        # This replaces:
        # x = torch.min(x, dim=1, keepdim=True)[0] # Apply minimum operation along the channel dimension
        # x = torch.tanh(x)
        # x = torch.tanh(x)
        x = self.conv2d_min_tanh_tanh.conv2d_min_tanh_tanh_hip(x)
        
        return x