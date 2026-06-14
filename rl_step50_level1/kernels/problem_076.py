import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv1d_standard_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv1d_standard_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int L_in,
    int C_out, int K, int S, int D) {

    // Calculate global index for the current output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (L_in - D * (K - 1) - 1) / S + 1;

    if (idx < total_output_elements) {
        // Decompose idx into (n, c_out, l_out) coordinates
        int n = idx / (C_out * (L_in - D * (K - 1) - 1) / S + 1);
        int c_out = (idx / ((L_in - D * (K - 1) - 1) / S + 1)) % C_out;
        int l_out = idx % ((L_in - D * (K - 1) - 1) / S + 1);

        // Initialize accumulator for the current output element
        float sum = 0.0f;

        // Calculate the starting position in the input tensor for the current convolution window
        int l_in_start = l_out * S;

        // Perform the 1D convolution for the current output element
        // This loop iterates over the input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // This loop iterates over the kernel elements (K)
            for (int k = 0; k < K; ++k) {
                // Calculate the input position for the current kernel element
                int l_in = l_in_start + k * D;

                // Check bounds for the input position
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
        output[n * C_out * (L_in - D * (K - 1) - 1) / S + 1 + c_out * ((L_in - D * (K - 1) - 1) / S + 1) + l_out] = sum;
    }
}

torch::Tensor conv1d_standard_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int dilation) {

    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size

    int S = stride; // Stride
    int D = dilation; // Dilation

    // Calculate output length using the formula for 1D convolution
    int L_out = (L_in - D * (K - 1) - 1) / S + 1;

    // Create the output tensor on the CUDA device
    auto output = torch::zeros({N, C_out, L_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C_out * L_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv1d_standard_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, L_in,
        C_out, K, S, D
    );

    return output;
}
"""

conv1d_standard = load_inline(
    name="conv1d_standard",
    cpp_sources=conv1d_standard_cpp_source,
    functions=["conv1d_standard_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the custom kernel
        # PyTorch's nn.Conv1d creates a weight tensor of shape (out_channels, in_channels, kernel_size)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        self.stride = stride
        self.dilation = dilation
        self.conv1d_standard = conv1d_standard

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the 1D convolution
        # The weight tensor is passed as a parameter to the custom kernel
        return self.conv1d_standard.conv1d_standard_hip(x, self.weight, self.stride, self.dilation)