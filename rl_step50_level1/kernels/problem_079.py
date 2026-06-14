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
        // Calculate the corresponding input length index for the current output index
        // For transposed convolution, the input length index `l_in` for a given output index `l_out`
        // is calculated as: l_in = (l_out - P) / S
        // We need to ensure that `l_in` is within the bounds of the input tensor.
        int l_in = (l_out - P) / S;

        // Check if the calculated `l_in` is within the bounds of the input tensor
        if (l_in >= 0 && l_in < L_in) {
            // Iterate over input channels
            for (int c_in = 0; c_in < C_in; ++c_in) {
                // Calculate the weight index for the current kernel element
                // The weight tensor has shape (C_out, C_in, K)
                // The kernel index `k` for a given output length `l_out` and input length `l_in`
                // is calculated as: k = l_out - l_in * S
                int k = l_out - l_in * S;
                if (k >= 0 && k < K) {
                    // Access input (N, C_in, L_in)
                    float input_val = input[n * C_in * L_in + c_in * L_in + l_in];
                    // Access weight (C_out, C_in, K)
                    float weight_val = weight[c_out * C_in * K + c_in * K + k];
                    sum += input_val * weight_val;
                }
            }
        }
        // Access bias (C_out)
        sum += bias[c_out];
        // Store result in output (N, C_out, L_out)
        output[n * C_out * L_out + c_out * L_out + l_out] = sum;
    }
}

torch::Tensor conv_transpose_1d_hip(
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
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size

    // Stride, padding, and dilation are provided as arguments
    int S = stride;
    int P = padding;
    int D = dilation;

    // Calculate output length using the formula for transposed convolution:
    // L_out = (L_in - 1) * S - 2 * P + D * (K - 1) + 1
    int L_out = (L_in - 1) * S - 2 * P + D * (K - 1) + 1;

    // Create the output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, L_out}, input.options());

    const int block_size = 256;
    const int num_blocks = (N * C_out * L_out + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_1d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, L_in,
        C_out, K, S, P, D,
        L_out);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weight and bias tensors for the custom kernel
        # PyTorch's nn.ConvTranspose1d creates weights of shape (in_channels, out_channels, kernel_size)
        # and bias of shape (out_channels).
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.conv_transpose_1d = conv_transpose_1d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed 1D convolution
        # The weight tensor needs to be transposed from (C_out, C_in, K) to (C_in, C_out, K)
        # as the custom kernel expects weights in the format (C_in, C_out, K).
        # PyTorch's nn.ConvTranspose1d stores weights in (C_out, C_in, K) format.
        weight_transposed = self.weight.transpose(0, 1)
        if self.bias is not None:
            return self.conv_transpose_1d.conv_transpose_1d_hip(x, weight_transposed, self.bias, self.stride, self.padding, self.dilation)
        else:
            # If bias is None, pass a zero tensor of shape (C_out) as the bias argument
            zero_bias = torch.zeros(self.weight.size(0), device=x.device, dtype=x.dtype)
            return self.conv_transpose_1d.conv_transpose_1d_hip(x, weight_transposed, zero_bias, self.stride, self.padding, self.dilation)