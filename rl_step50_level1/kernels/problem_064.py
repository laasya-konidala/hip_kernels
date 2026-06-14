import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose_1d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int L_in,
    int C_out, int K, int S, int P, int OP, int G) {

    // Calculate global index for the current output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (L_in - 1) * S + OP;

    if (idx < total_output_elements) {
        // Decompose the linear output index 'idx' into its N, C_out, and L_out components
        // L_out is the length dimension of the output tensor
        int L_out = idx % ((L_in - 1) * S + OP);
        int temp = idx / ((L_in - 1) * S + OP);
        int C_out_idx = temp % C_out;
        int N_idx = temp / C_out;

        // Initialize accumulator for the current output element
        float sum = 0.0f;

        // Determine the input channel group and output channel group
        int input_group_idx = C_out_idx / (C_out / G);
        int output_group_idx = C_out_idx / (C_out / G);

        // Calculate the starting channel index for the current group
        int input_group_start_channel = input_group_idx * (C_in / G);
        int output_group_start_channel = output_group_idx * (C_out / G);

        // Iterate over the channels in the current input group
        for (int c_in = input_group_start_channel; c_in < input_group_start_channel + (C_in / G); ++c_in) {
            // Calculate the corresponding output channel index for the current input channel
            int c_out = output_group_start_channel + (c_in - input_group_start_channel);

            // Calculate the starting index for the weight tensor slice
            // The weight tensor has shape (C_out, C_in // G, K)
            // We need to access the slice for output channel c_out and input channel c_in
            int weight_offset = c_out * (C_in / G) * K + (c_in - input_group_start_channel) * K;

            // Iterate over the kernel elements
            for (int k = 0; k < K; ++k) {
                // Calculate the input length index for the current kernel element
                // The input tensor has shape (N, C_in, L_in)
                // We need to access the element at length index (L_out - k) / S
                int l_in_idx = L_out - k - OP;

                // Check if the current input length index is within the bounds of the input tensor
                if (l_in_idx >= 0 && l_in_idx < L_in) {
                    // Access the input element
                    float input_val = input[N_idx * C_in * L_in + c_in * L_in + l_in_idx];

                    // Access the weight element
                    float weight_val = weight[weight_offset + k];

                    // Accumulate the product
                    sum += input_val * weight_val;
                }
            }
        }

        // Add bias if it is provided
        if (bias != nullptr) {
            sum += bias[C_out_idx];
        }

        // Store the final result in the output tensor
        // The output tensor has shape (N, C_out, L_out)
        output[idx] = sum;
    }
}

torch::Tensor conv_transpose_1d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int output_padding,
    int groups) {

    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size

    // Calculate output length using the formula for transposed convolution
    // L_out = (L_in - 1) * S - 2P + K + OP
    int S = stride; // Stride
    int P = padding; // Padding
    int OP = output_padding; // Output padding
    int L_out = (L_in - 1) * S - 2 * P + K + OP;

    // Create the output tensor on the CUDA device
    auto output = torch::zeros({N, C_out, L_out}, input.options());

    // Get raw pointers to the tensor data
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    // Calculate the total number of elements in the output tensor
    int total_output_elements = N * C_out * L_out;

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_1d_kernel<<<num_blocks, block_size>>>(
        input_ptr, weight_ptr, bias_ptr, output_ptr,
        N, C_in, L_in,
        C_out, K, S, P, OP, groups);

    return output;
}
"""

conv_transpose_1d = load_inline(
    name="conv_transpose_1d",
    cpp_sources=conv_transpose_1d_cpp_source,
    functions=["conv_transpose_1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution parameters
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.bias_flag = bias
        self.conv_transpose_1d = conv_transpose_1d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        # The weight tensor has shape (out_channels, in_channels // groups, kernel_size)
        # The bias tensor has shape (out_channels,)
        return self.conv_transpose_1d.conv_transpose_1d_hip(
            x,
            self.weight,
            self.bias if self.bias_flag else torch.zeros(0), # Pass an empty tensor if bias is not used
            self.stride,
            self.padding,
            self.output_padding,
            self.groups
        )