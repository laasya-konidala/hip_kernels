import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused Softmax and MaxPool3d
fused_softmax_maxpool_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, fmaxf
#include <cfloat> // For FLT_MAX

// Helper function for Softmax along dimension 1 (channels)
// This function computes the sum of exp(x) for normalization
// Input: x_ptr (pointer to input tensor data), C (number of channels), D*H*W (spatial elements per sample)
// Output: sum_exp_ptr (pointer to output sum of exps, one per spatial element)
__global__ void softmax_sum_exp_kernel(const float* x_ptr, float* sum_exp_ptr, int C, int DHW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < DHW) {
        float sum_exp_val = 0.0f;
        // Iterate through channels for the current spatial element
        for (int c = 0; c < C; ++c) {
            sum_exp_val += expf(x_ptr[idx * C + c]);
        }
        sum_exp_ptr[idx] = sum_exp_val;
    }
}

// Helper function for Softmax along dimension 1 (channels)
// This function computes the Softmax for each channel
// Input: x_ptr (pointer to input tensor data), sum_exp_ptr (pointer to sum of exps), C (number of channels), D*H*W (spatial elements per sample)
// Output: out_ptr (pointer to output softmax tensor data)
__global__ void softmax_kernel(const float* x_ptr, const float* sum_exp_ptr, float* out_ptr, int C, int DHW) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < DHW) {
        // Iterate through channels for the current spatial element
        for (int c = 0; c < C; ++c) {
            float val = x_ptr[idx * C + c];
            out_ptr[idx * C + c] = expf(val) / sum_exp_ptr[idx];
        }
    }
}

// Fused kernel for Softmax (along dim=1) followed by MaxPool3d (with kernel_size=2, stride=2)
// This kernel takes an input tensor of shape (N, C, D, H, W),
// applies Softmax along dimension 1 (channels), and then performs a MaxPool3d
// with kernel_size=2 and stride=2 along dimensions 2, 3, and 4 (D, H, W).
// The output tensor will have shape (N, C, D/2, H/2, W/2).
__global__ void fused_softmax_maxpool_kernel(const float* input_ptr, float* output_ptr,
                                            int N, int C, int D, int H, int W) {
    // Each thread processes one element of the output tensor (N, C, D/2, H/2, W/2)
    int total_output_elements = N * C * (D / 2) * (H / 2) * (W / 2);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_output_elements) {
        // Decompose the linear output index 'idx' into its NCDHW components
        // For output tensor (N, C, D/2, H/2, W/2)
        int w_out = idx % (W / 2);
        int h_out = (idx / (W / 2)) % (H / 2);
        int d_out = (idx / ((W / 2) * (H / 2))) % (D / 2);
        int c_out = (idx / ((W / 2) * (H / 2) * (D / 2))) % C;
        int n_out = idx / ((W / 2) * (H / 2) * (D / 2) * C);

        // Initialize max_val for the current output element
        float max_val = -FLT_MAX; // Initialize with a very small float value

        // Iterate over the 2x2x2 pooling window in the input tensor
        // The window is centered at (d_out, h_out, w_out) in the output tensor
        for (int dd = 0; dd < 2; ++dd) {
            for (int hh = 0; hh < 2; ++hh) {
                for (int ww = 0; ww < 2; ++ww) {
                    // Calculate the corresponding input spatial coordinates (d_in, h_in, w_in)
                    int d_in = d_out * 2 + dd;
                    int h_in = h_out * 2 + hh;
                    int w_in = w_out * 2 + ww;

                    // Calculate the linear index for the input element (N, C, D, H, W)
                    // We need to access the Softmax output, which has the same shape as the input
                    // to MaxPool3d, i.e., (N, C, D, H, W).
                    int input_linear_idx = n_out * C * D * H * W + c_out * D * H * W + d_in * H * W + h_in * W + w_in;

                    // Update max_val if the current input element is greater
                    max_val = fmaxf(max_val, input_ptr[input_linear_idx]);
                }
            }
        }
        // Store the maximum value found in the output tensor
        output_ptr[idx] = max_val;
    }
}

// PyTorch wrapper function for fused Softmax (along dim=1) and MaxPool3d (with kernel_size=2, stride=2)
torch::Tensor fused_softmax_maxpool_hip(torch::Tensor input) {
    // Ensure input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor (N, C, D, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Output tensor for Softmax will have the same shape as input (N, C, D, H, W)
    torch::Tensor softmax_out = torch::zeros_like(input);
    // Output tensor for MaxPool3d will have shape (N, C, D/2, H/2, W/2)
    torch::Tensor maxpool_out = torch::zeros({N, C, D / 2, H / 2, W / 2}, input.options());

    // --- Softmax along dimension 1 (channels) ---
    // Softmax requires two passes: first for sum of exps, second for division.
    // Each spatial element (D*H*W) needs its own sum of exps for normalization.

    // Tensor for sum of exps, shape (D, H, W)
    torch::Tensor sum_exp_tensor = torch::zeros({D, H, W}, input.options());
    int DHW = D * H * W;

    // Launch kernel for sum of exps
    const int block_size_sum_exp = 256;
    const int num_blocks_sum_exp = (DHW + block_size_sum_exp - 1) / block_size_sum_exp;
    softmax_sum_exp_kernel<<<num_blocks_sum_exp, block_size_sum_exp>>>(
        input.data_ptr<float>(),     // Input data pointer (N, C, D, H, W)
        sum_exp_tensor.data_ptr<float>(), // Output sum_exp data pointer (D, H, W)
        C, DHW
    );

    // Launch kernel for Softmax computation
    const int block_size_softmax = 256;
    const int num_blocks_softmax = (DHW + block_size_softmax - 1) / block_size_softmax;
    softmax_kernel<<<num_blocks_softmax, block_size_softmax>>>(
        input.data_ptr<float>(),     // Input data pointer (N, C, D, H, W)
        sum_exp_tensor.data_ptr<float>(), // Sum of exps data pointer (D, H, W)
        softmax_out.data_ptr<float>(),    // Output softmax data pointer (N, C, D, H, W)
        C, DHW
    );

    // --- MaxPool3d with kernel_size=2, stride=2 ---
    // The input to MaxPool3d is the output of Softmax, which has shape (N, C, D, H, W).
    // The output of MaxPool3d will have shape (N, C, D/2, H/2, W/2).

    // Total number of elements in the output of MaxPool3d
    int total_output_elements_maxpool = N * C * (D / 2) * (H / 2) * (W / 2);

    // Launch the fused MaxPool3d kernel
    const int block_size_maxpool = 256;
    const int num_blocks_maxpool = (total_output_elements_maxpool + block_size_maxpool - 1) / block_size_maxpool;
    fused_softmax_maxpool_kernel<<<num_blocks_maxpool, block_size_maxpool>>>(
        softmax_out.data_ptr<float>(), // Input data pointer (N, C, D, H, W) from Softmax
        maxpool_out.data_ptr<float>(), // Output data pointer (N, C, D/2, H/2, W/2)
        N, C, D, H, W
    );

    return maxpool_out;
}
"""

# Load the fused HIP kernel
fused_softmax_maxpool = load_inline(
    name="fused_softmax_maxpool",
    cpp_sources=fused_softmax_maxpool_cpp_source,
    functions=["fused_softmax_maxpool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the CUDA device
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        # Store the fused HIP kernel for Softmax and MaxPool3d
        self.fused_softmax_maxpool = fused_softmax_maxpool

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for Softmax (along dim=1) and MaxPool3d (with kernel_size=2, stride=2)
        # This replaces:
        # x = torch.softmax(x, dim=1)
        # x = self.pool1(x)
        # x = self.pool2(x)
        x = self.fused_softmax_maxpool.fused_softmax_maxpool_hip(x)
        
        return x