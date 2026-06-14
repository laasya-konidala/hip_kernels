import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_avgpool_sigmoid_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void fused_avgpool_sigmoid_sum_kernel(const float* input, float* output,
                                                int N, int C, int H_in, int W_in,
                                                int pool_kernel_size) {
    // Each block processes one (N, C) slice
    int nc_idx = blockIdx.x;

    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the output spatial dimensions for average pooling
    // For simplicity, assume stride = pool_kernel_size and padding = 0
    int H_out = H_in / pool_kernel_size;
    int W_out = W_in / pool_kernel_size;

    // Calculate the total number of elements in the input (N, C) slice
    long long input_slice_size = (long long)C * H_in * W_in;

    // Calculate the starting index for the current (N, C) slice in the input tensor
    long long input_slice_offset = (long long)n * input_slice_size;

    // Calculate the starting index for the current (N, C) slice in the output tensor
    // The output tensor has shape (N, C)
    long long output_slice_offset = (long long)n * C + c;

    // Each thread processes one element of the output (N, C) tensor
    if (nc_idx < (long long)N * C) {
        float sum_sigmoid = 0.0f;
        // Iterate over the output spatial dimensions (H_out, W_out)
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                // Calculate the sum of the current pooling window
                float window_sum = 0.0f;
                int window_elements = 0;
                for (int kh = 0; kh < pool_kernel_size; ++kh) {
                    for (int kw = 0; kw < pool_kernel_size; ++kw) {
                        int h_in = h_out * pool_kernel_size + kh;
                        int w_in = w_out * pool_kernel_size + kw;
                        // Calculate the linear index for the input element (n, c, h_in, w_in)
                        long long input_linear_idx = input_slice_offset + (long long)c * H_in * W_in + (long long)h_in * W_in + w_in;
                        window_sum += input[input_linear_idx];
                        window_elements++;
                    }
                }
                // Calculate average for the window
                float avg_val = window_sum / window_elements;
                // Apply sigmoid activation
                float sigmoid_val = 1.0f / (1.0f + expf(-avg_val));
                sum_sigmoid += sigmoid_val;
            }
        }
        // Store the final sum of sigmoid values in the output tensor
        output[output_slice_offset] = sum_sigmoid;
    }
}

torch::Tensor fused_avgpool_sigmoid_sum_hip(torch::Tensor input, int pool_kernel_size) {
    // Ensure input tensor is on the CUDA device and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous().cuda();

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Create an empty output tensor on the CUDA device with shape (N, C)
    auto output = torch::empty({N, C}, input.options());

    // Each block processes one (N, C) pair. So, num_blocks = N * C.
    int num_nc_pairs = N * C;
    const int block_size = 256; 
    int num_blocks = (num_nc_pairs + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_avgpool_sigmoid_sum_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, H_in, W_in,            // Dimensions passed to the kernel
        pool_kernel_size             // Pooling kernel size
    );

    return output;
}
"""

fused_avgpool_sigmoid_sum = load_inline(
    name="fused_avgpool_sigmoid_sum",
    cpp_sources=conv_avgpool_sigmoid_sum_cpp_source,
    functions=["fused_avgpool_sigmoid_sum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.pool_kernel_size = pool_kernel_size
        self.fused_avgpool_sigmoid_sum = fused_avgpool_sigmoid_sum

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for average pooling, sigmoid, and summation
        # The output of this kernel will be (N, C)
        x = self.fused_avgpool_sigmoid_sum.fused_avgpool_sigmoid_sum_hip(x, self.pool_kernel_size)
        
        return x