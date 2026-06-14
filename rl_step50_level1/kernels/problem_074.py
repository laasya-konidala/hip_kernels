import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_1d_dilated_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose_1d_dilated_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int L_in,
    int C_out, int K, int S, int P, int D,
    int L_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C_out * L_out;

    if (idx < total_elements_out) {
        // Decompose idx into N, C_out, L_out coordinates
        int n = idx / (C_out * L_out);
        int c_out = (idx / L_out) % C_out;
        int l_out = idx % L_out;

        float sum = 0.0f;
        // Calculate the input length for the current output channel
        // For transposed conv, L_in = (L_out - 1) * S - 2 * P + K
        int L_in_for_c_out = (L_out - 1) * S - 2 * P + K;

        // Iterate over input channels
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Iterate over kernel elements
            for (int k = 0; k < K; ++k) {
                // Calculate the input position that contributes to the current output position
                // l_in = l_out - k * D
                int l_in = l_out - k * D;

                // Check bounds for input
                if (l_in >= 0 && l_in < L_in_for_c_out) {
                    // Calculate the flattened index for input (N, C_in, L_in)
                    int input_idx = n * C_in * L_in_for_c_out + c_in * L_in_for_c_out + l_in;
                    // Calculate the flattened index for weight (C_out, C_in, K)
                    int weight_idx = c_out * C_in * K + c_in * K + k;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
        // Calculate the flattened index for output (N, C_out, L_out)
        int output_idx = n * C_out * L_out + c_out * L_out + l_out;
        output[output_idx] = sum;
        
        // Add bias if provided
        if (bias != nullptr) {
            output[output_idx] += bias[c_out];
        }
    }
}

torch::Tensor conv_transpose_1d_dilated_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int stride,
    int padding,
    int dilation) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();
    if (bias.defined()) {
        bias = bias.contiguous();
    }

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size

    // Calculate output length using the formula for transposed convolution
    // L_out = (L_in - 1) * S - 2 * P + K
    int L_out = (L_in - 1) * stride - 2 * padding + K;

    // Create the output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, L_out}, input.options());

    const int block_size = 256;
    const int total_elements_out = N * C_out * L_out;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_1d_dilated_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.defined() ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        N, C_in, L_in,
        C_out, K, stride, padding, dilation,
        L_out);

    return output;
}
"""

conv_transpose_1d_dilated = load_inline(
    name="conv_transpose_1d_dilated",
    cpp_sources=conv_transpose_1d_dilated_cpp_source,
    functions=["conv_transpose_1d_dilated_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weight and bias tensors and move them to the GPU
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size)).cuda()
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels)).cuda()
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.conv_transpose_1d_dilated = conv_transpose_1d_dilated

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()
        return self.conv_transpose_1d_dilated.conv_transpose_1d_dilated_hip(
            x,
            self.weight,
            self.bias,
            self.stride,
            self.padding,
            self.dilation
        )