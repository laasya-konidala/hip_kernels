import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_max_kernel_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX
#include <cmath>   // For expf, logf, fmaxf, fminf

// Fused kernel for MaxPool3d (kernel_size=2, stride=2), LogSumExp (dim=1, keepdim=True), and ReLU.
// Input tensor is assumed to be 5D (N, C, D, H, W).
// Output tensor will be 5D (N, 1, D/2, H/2, W/2).
__global__ void fused_maxpool_logsumexp_relu_kernel(const float* input, float* output,
                                                     int N, int C, int D, int H, int W) {
    // Each thread processes one element in the output tensor (N, D/2, H/2, W/2).
    // The total number of output elements is N * (D/2) * (H/2) * (W/2).
    long long total_output_elements = (long long)N * D * H * W / 8;
    long long out_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (out_idx < total_output_elements) {
        // Map out_idx to (n, d_out, h_out, w_out) coordinates
        long long temp_idx = out_idx;
        int w_out = temp_idx % (W / 2);
        temp_idx /= (W / 2);
        int h_out = temp_idx % (H / 2);
        temp_idx /= (H / 2);
        int d_out = temp_idx % (D / 2);
        temp_idx /= (D / 2);
        int n = temp_idx;

        float max_val = -FLT_MAX; // Initialize with a very small float value
        float sum_exp_val = 0.0f;

        // Iterate over the 2x2x2 window in the input tensor for max pooling
        // and calculate sum of exponentials for logsumexp.
        for (int c = 0; c < C; ++c) {
            for (int dd = 0; dd < 2; ++dd) {
                for (int hh = 0; hh < 2; ++hh) {
                    for (int ww = 0; ww < 2; ++ww) {
                        int current_d = d_out * 2 + dd;
                        int current_h = h_out * 2 + hh;
                        int current_w = w_out * 2 + ww;

                        // Calculate linear index for input (N, C, D, H, W)
                        long long input_linear_idx = (long long)n * C * D * H * W +
                                                     (long long)c * D * H * W +
                                                     (long long)current_d * H * W +
                                                     (long long)current_h * W +
                                                     (long long)current_w;

                        float val = input[input_linear_idx];
                        max_val = fmaxf(max_val, val); // Update max_val for max pooling
                        sum_exp_val += expf(val);       // Accumulate exp(val) for logsumexp
                    }
                }
            }
        }

        // Calculate logsumexp: log(sum_exp_val)
        float logsumexp_val = logf(sum_exp_val);

        // Apply ReLU: max(0, logsumexp_val)
        float relu_val = fmaxf(0.0f, logsumexp_val);

        // Store the final result in the output tensor (N, 1, D/2, H/2, W/2)
        // The channel dimension (C) for output is 0 as keepdim=True
        long long output_linear_idx = (long long)n * D * H * W / 8 +
                                     (long long)d_out * H * W / 4 +
                                     (long long)h_out * W / 2 +
                                     (long long)w_out;
        output[output_linear_idx] = relu_val;
    }
}

torch::Tensor fused_maxpool_logsumexp_relu_hip(torch::Tensor input) {
    // Ensure input tensor is on the CUDA device and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Output dimensions for MaxPool3d (kernel_size=2, stride=2) are D/2, H/2, W/2
    // LogSumExp (dim=1, keepdim=True) reduces C to 1, keeping the dimension
    // ReLU does not change the shape
    int D_out = D / 2;
    int H_out = H / 2;
    int W_out = W / 2;

    // Create an empty output tensor on the CUDA device with the calculated shape and data type
    auto output = torch::empty({N, 1, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    // Total number of elements in the output tensor
    long long total_output_elements = (long long)N * D_out * H_out * W_out;
    // Calculate the number of blocks needed
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_maxpool_logsumexp_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, D, H, W                // Dimensions passed to the kernel
    );

    return output;
}
"""

fused_maxpool_logsumexp_relu = load_inline(
    name="fused_maxpool_logsumexp_relu",
    cpp_sources=conv3d_max_kernel_source,
    functions=["fused_maxpool_logsumexp_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.fused_maxpool_logsumexp_relu = fused_maxpool_logsumexp_relu

    def forward(self, x):
        # Perform the 3D convolution operation
        x = self.conv(x)
        
        # Call the fused HIP kernel for MaxPool3d, LogSumExp, and ReLU
        # This replaces:
        # x = self.max_pool(x)
        # x = torch.logsumexp(x, dim=1, keepdim=True)
        # x = torch.relu(x)
        x = self.fused_maxpool_logsumexp_relu.fused_maxpool_logsumexp_relu_hip(x)
        
        return x