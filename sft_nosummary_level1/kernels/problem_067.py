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
#include <cmath> // For floorf

// Helper function to calculate output length based on input parameters
int calculate_output_length(int input_length, int kernel_size, int stride, int padding, int dilation) {
    // Using the formula: output_length = floor((input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride) + 1
    // The floorf function is used to ensure the result is an integer.
    return static_cast<int>(std::floor(static_cast<float>(input_length + 2 * padding - dilation * (kernel_size - 1) - 1) / static_cast<float>(stride))) + 1;
}

__global__ void conv1d_kernel(
    const float* input, // Input tensor data (N, C_in, L_in)
    const float* weight, // Weight tensor data (C_out, C_in, K)
    float* output, // Output tensor data (N, C_out, L_out)
    int N, int C_in, int L_in, int C_out, int K, int stride, int padding, int dilation) {

    // Calculate global index for the current output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the output tensor
    int total_output_elements = N * C_out * calculate_output_length(L_in, K, stride, padding, dilation);

    if (idx < total_output_elements) {
        // Decompose the linear index 'idx' into (n, c_out, l_out) coordinates
        int n = idx / (C_out * calculate_output_length(L_in, K, stride, padding, dilation));
        int c_out_idx = (idx / calculate_output_length(L_in, K, stride, padding, dilation)) % C_out;
        int l_out = idx % calculate_output_length(L_in, K, stride, padding, dilation);

        float sum = 0.0f;
        // Loop through input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Access the weight slice for (c_out_idx, c_in, :)
            const float* current_weight_slice = weight + c_out_idx * C_in * K + c_in * K;

            // Loop through kernel elements (K)
            for (int k = 0; k < K; ++k) {
                int input_l = l_out * stride + k * dilation - padding;
                // Check bounds for input tensor
                if (input_l >= 0 && input_l < L_in) {
                    // Access input data (n, c_in, input_l)
                    const float* current_input_data = input + n * C_in * L_in + c_in * L_in + input_l;
                    sum += current_weight_slice[k] * (*current_input_data);
                }
            }
        }

        // Store the computed sum in the output tensor (n, c_out_idx, l_out)
        output[n * C_out * calculate_output_length(L_in, K, stride, padding, dilation) +
               c_out_idx * calculate_output_length(L_in, K, stride, padding, dilation) +
               l_out] = sum;
    }
}

torch::Tensor conv1d_hip(torch::Tensor input, torch::Tensor weight, int stride, int padding, int dilation) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size

    // Calculate output length using the helper function
    int L_out = calculate_output_length(L_in, K, stride, padding, dilation);

    // Create the output tensor on the same device as input
    auto output = torch::empty({N, C_out, L_out}, input.options());

    const int block_size = 256;
    const int total_output_elements = N * C_out * L_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    conv1d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, L_in, C_out, K, stride, padding, dilation);

    return output;
}
"""

conv1d = load_inline(
    name="conv1d",
    cpp_sources=conv1d_cpp_source,
    functions=["conv1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv1d = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias).cuda()
        
        # Store the loaded HIP function reference
        self.conv1d_hip_func = conv1d.conv1d_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Extract parameters from the nn.Conv1d layer
        weight = self.conv1d.weight
        stride = self.conv1d.stride[0]
        padding = self.conv1d.padding[0]
        dilation = self.conv1d.dilation[0]

        # Call the custom HIP convolution function
        return self.conv1d_hip_func(x, weight, stride, padding, dilation)