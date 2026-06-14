import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_square_kernel_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv2d_square_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K, int S, int P, int D, int G) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in + 2 * P - D * (K - 1) - 1) / S + 1;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out
        int w_out = idx % ((H_in + 2 * P - D * (K - 1) - 1) / S + 1);
        int h_out = (idx / ((H_in + 2 * P - D * (K - 1) - 1) / S + 1)) % ((H_in + 2 * P - D * (K - 1) - 1) / S + 1);
        int c_out = (idx / (((H_in + 2 * P - D * (K - 1) - 1) / S + 1) * ((H_in + 2 * P - D * (K - 1) - 1) / S + 1))) % C_out;
        int n = idx / (C_out * (((H_in + 2 * P - D * (K - 1) - 1) / S + 1) * ((H_in + 2 * P - D * (K - 1) - 1) / S + 1));

        // Calculate input window start
        int h_start = h_out * S - P;
        int w_start = w_out * S - P;

        // Output value for current thread
        float out_val = 0.0f;

        // Loop over input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Check if current input channel belongs to the current group
            if (c_in % G == c_out % G) {
                // Loop over kernel elements
                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        // Calculate input spatial coordinates
                        int h_in = h_start + k_h * D;
                        int w_in = w_start + k_w * D;

                        // Check bounds for input
                        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            // Calculate flattened indices
                            int input_idx = n * (C_in * H_in * W_in) + c_in * (H_in * W_in) + h_in * W_in + w_in;
                            int weight_idx = c_out * (C_in / G * K * K) + (c_in / G) * (K * K) + k_h * K + k_w;
                            // Accumulate output
                            out_val += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
            }
        }
        // Store output
        int output_idx = n * (C_out * ((H_in + 2 * P - D * (K - 1) - 1) / S + 1) * ((H_in + 2 * P - D * (K - 1) - 1) / S + 1)) +
                         c_out * (((H_in + 2 * P - D * (K - 1) - 1) / S + 1) * ((H_in + 2 * P - D * (K - 1) - 1) / S + 1)) +
                         h_out * ((H_in + 2 * P - D * (K - 1) - 1) / S + 1) + w_out;
        output[output_idx] = out_val;
    }
}

torch::Tensor conv2d_square_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel, K = weight.size(2) = weight.size(3)

    // Stride, padding, dilation, groups are provided as single integers
    int S = stride;
    int P = padding;
    int D = dilation;
    int G = groups;

    // Calculate output dimensions
    int H_out = (H_in + 2 * P - D * (K - 1) - 1) / S + 1;
    int W_out = (W_in + 2 * P - D * (K - 1) - 1) / S + 1;

    // Create output tensor
    torch::Tensor output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv2d_square_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, S, P, D, G);

    return output;
}
"""

conv2d_square = load_inline(
    name="conv2d_square",
    cpp_sources=conv2d_square_kernel_cpp_source,
    functions=["conv2d_square_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weight tensor and move to GPU
        self.weight = torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size).cuda()
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.conv2d_square = conv2d_square

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()
        return self.conv2d_square.conv2d_square_hip(x, self.weight, self.stride, self.padding, self.dilation, self.groups)