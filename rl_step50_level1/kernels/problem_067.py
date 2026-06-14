import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv1d_kernel(const float* input, const float* weight, float* output,
                              int N, int C_in, int L_in, int C_out, int K, int S, int P, int D) {
    // Calculate global index for the current output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * ((L_in + 2 * P - D * (K - 1) - 1) / S + 1);

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, and L_out coordinates
        int n = idx / (C_out * ((L_in + 2 * P - D * (K - 1) - 1) / S + 1));
        int c_out = (idx / ((L_in + 2 * P - D * (K - 1) - 1) / S + 1)) % C_out;
        int l_out = idx % ((L_in + 2 * P - D * (K - 1) - 1) / S + 1);

        // Initialize accumulator for the current output element
        float sum = 0.0f;

        // Calculate the starting position in the input tensor for the current convolution window
        int l_in_start = l_out * S - P;

        // Iterate over input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Iterate over kernel elements (K)
            for (int k = 0; k < K; ++k) {
                // Calculate the input position for the current kernel element
                int l_in = l_in_start + k * D;

                // Check if the current input position is within the bounds of the input tensor
                if (l_in >= 0 && l_in < L_in) {
                    // Access input data (N, C_in, L_in)
                    float input_val = input[n * C_in * L_in + c_in * L_in + l_in];
                    // Access weight data (C_out, C_in, K)
                    float weight_val = weight[c_out * C_in * K + c_in * K + k];
                    // Accumulate the product
                    sum += input_val * weight_val;
                }
            }
        }
        // Store the result in the output tensor (N, C_out, L_out)
        output[n * C_out * ((L_in + 2 * P - D * (K - 1) - 1) / S + 1) + c_out * ((L_in + 2 * P - D * (K - 1) - 1) / S + 1) + l_out] = sum;
    }
}

torch::Tensor conv1d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride, int padding, int dilation) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size

    // Calculate output length using the formula for 1D convolution
    int L_out = (L_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

    // Create the output tensor with the calculated shape and options (dtype, device) from input
    auto output = torch::zeros({N, C_out, L_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C_out * L_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv1d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        weight.data_ptr<float>(),    // Pointer to weight data
        output.data_ptr<float>(),    // Pointer to output data
        N, C_in, L_in,               // Input dimensions
        C_out, K,                    // Output channels, kernel size
        stride, padding, dilation    // Stride, padding, dilation
    );

    return output;
}
"""

conv1d_custom = load_inline(
    name="conv1d_custom",
    cpp_sources=conv1d_cpp_source,
    functions=["conv1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the custom convolution kernel
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        # Store other parameters for the custom convolution kernel
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        # The custom kernel does not support groups != 1 or bias != False
        if groups != 1:
            raise ValueError("Custom conv1d kernel only supports groups=1")
        if bias:
            raise ValueError("Custom conv1d kernel does not support bias")
        
        # Store a reference to the custom conv1d function
        self.conv1d_hip = conv1d_custom.conv1d_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP convolution function
        return self.conv1d_hip(x, self.weight, self.stride, self.padding, self.dilation)