import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_min_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fminf
#include <cfloat> // For FLT_MAX

// Kernel for applying minimum along dimension 2 (D) of a 5D tensor (N, C, D, H, W)
// Input tensor shape: (N, C, D, H, W)
// Output tensor shape: (N, C, H, W)
// Each thread computes one element of the output tensor.
__global__ void conv3d_min_kernel(const float* input, float* output, int N, int C, int D, int H, int W) {
    // Calculate global flattened index for the output tensor
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the output tensor
    int total_output_elements = N * C * H * W;

    if (idx < total_output_elements) {
        // Decompose flattened index to N, C, H, W coordinates for the output
        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int c_out = (idx / (W * H)) % C;
        int n_out = idx / (W * H * C);

        // Initialize minimum value to the maximum possible float value
        float current_min = FLT_MAX;

        // Iterate through the D dimension of the input tensor to find the minimum
        // Input tensor shape: (N, C, D, H, W)
        // Accessing element (n_out, c_out, d_in, h_out, w_out)
        for (int d_in = 0; d_in < D; ++d_in) {
            int input_idx = n_out * C * D * H * W +
                            c_out * D * H * W +
                            d_in * H * W +
                            h_out * W +
                            w_out;
            current_min = fminf(current_min, input[input_idx]);
        }
        
        // Store the minimum value found in the output tensor
        // Output tensor shape: (N, C, H, W)
        // Accessing element (n_out, c_out, h_out, w_out)
        int output_idx = n_out * C * H * W +
                         c_out * H * W +
                         h_out * W +
                         w_out;
        output[output_idx] = current_min;
    }
}

// Kernel for applying softmax along dimension 1 (C) of a 4D tensor (N, C, H, W)
// Input tensor shape: (N, C, H, W)
// Output tensor shape: (N, C, H, W)
// Each thread computes one element of the output tensor.
__global__ void conv3d_softmax_kernel(const float* input, float* output, int N, int C, int H, int W) {
    // Calculate global flattened index for the input tensor
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the input tensor
    int total_input_elements = N * C * H * W;

    if (idx < total_input_elements) {
        // Decompose flattened index to N, C, H, W coordinates for the input
        int w_in = idx % W;
        int h_in = (idx / W) % H;
        int c_in = (idx / (W * H)) % C;
        int n_in = idx / (W * H * C);

        // Calculate the sum of exponentials for the denominator of softmax
        float sum_exp = 0.0f;
        // Iterate through the C dimension for the current N, H, W location
        for (int c = 0; c < C; ++c) {
            int input_idx = n_in * C * H * W +
                            c * H * W +
                            h_in * W +
                            w_in;
            sum_exp += expf(input[input_idx]);
        }

        // Calculate the exponential of the current input value
        float current_exp = expf(input[idx]);

        // Store the softmax value in the output tensor
        output[idx] = current_exp / sum_exp;
    }
}

// PyTorch wrapper for conv3d_min_kernel
torch::Tensor conv3d_min_hip(torch::Tensor input) {
    // Ensure input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor (N, C, D, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the CUDA device with shape (N, C, H, W)
    auto output = torch::empty({N, C, H, W}, input.options());

    // Calculate kernel launch parameters
    int total_output_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv3d_min_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}

// PyTorch wrapper for conv3d_softmax_kernel
torch::Tensor conv3d_softmax_hip(torch::Tensor input) {
    // Ensure input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor on the CUDA device with the same shape as input
    auto output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_input_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_input_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv3d_softmax_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W
    );

    return output;
}
"""

conv3d_min_softmax = load_inline(
    name="conv3d_min_softmax",
    cpp_sources=conv3d_min_softmax_cpp_source,
    functions=["conv3d_min_hip", "conv3d_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dim):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        self.dim = dim
        self.conv3d_min = conv3d_min_softmax
        self.conv3d_softmax = conv3d_min_softmax

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)

        # Apply minimum along the specified dimension (dimension 2, which is D)
        # The custom HIP kernel expects a 5D tensor (N, C, D, H, W)
        # and produces a 4D tensor (N, C, H, W).
        if self.dim == 2:
            x = self.conv3d_min.conv3d_min_hip(x)
        else:
            # If the dimension is not 2, use PyTorch's min operation
            x = torch.min(x, dim=self.dim)[0]

        # Apply softmax along dimension 1 (channel dimension)
        # The custom HIP kernel expects a 4D tensor (N, C, H, W)
        # and produces a 4D tensor (N, C, H, W).
        x = self.conv3d_softmax.conv3d_softmax_hip(x)
        
        return x