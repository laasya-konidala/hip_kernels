import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

depthwise_conv2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void depthwise_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C, int H_in, int W_in,
    int K, int S, int P,
    int H_out, int W_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C * H_out * W_out;

    if (idx < total_elements_out) {
        // Decompose idx into N, C, H_out, W_out
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / (W_out * H_out)) % C;
        int n = idx / (W_out * H_out * C);

        float sum = 0.0f;
        // Calculate input window for the current output pixel
        int h_start = h_out * S - P;
        int w_start = w_out * S - P;

        // Iterate over the kernel
        for (int kh = 0; kh < K; ++kh) {
            for (int kw = 0; kw < K; ++kw) {
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                // Check bounds for input
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    // Calculate linear index for input (NCHW format)
                    int input_idx = n * (C * H_in * W_in) + c * (H_in * W_in) + h_in * W_in + w_in;
                    // Calculate linear index for weight (CKHW format)
                    int weight_idx = c * (K * K) + kh * K + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
        // Calculate linear index for output (NCHW format)
        int output_idx = n * (C * H_out * W_out) + c * (H_out * W_out) + h_out * W_out + w_out;
        output[output_idx] = sum;
    }
}

torch::Tensor depthwise_conv2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int K = weight.size(2); // Kernel size (assuming square kernel, KxK)
    int S = stride;         // Stride
    int P = padding;        // Padding

    // Calculate output dimensions based on the formula:
    // Output = (Input - Kernel + 2*Padding) / Stride + 1
    int H_out = (H_in - K + 2 * P) / S + 1;
    int W_out = (W_in - K + 2 * P) / S + 1;

    // Create the output tensor with the calculated shape and same options (dtype, device) as input
    auto output = torch::zeros({N, C, H_out, W_out}, input.options());

    // Get raw pointers to the tensor data
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    int total_output_elements = N * C * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    depthwise_conv2d_kernel<<<num_blocks, block_size>>>(
        input_ptr, weight_ptr, output_ptr,
        N, C, H_in, W_in,
        K, S, P,
        H_out, W_out);

    return output;
}
"""

depthwise_conv2d = load_inline(
    name="depthwise_conv2d",
    cpp_sources=depthwise_conv2d_cpp_source,
    functions=["depthwise_conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the depthwise convolution
        # PyTorch's nn.Conv2d with groups=in_channels initializes weights per output channel
        self.weight = nn.Parameter(torch.randn(in_channels, 1, kernel_size, kernel_size))
        self.stride = stride
        self.padding = padding
        self.depthwise_conv2d = depthwise_conv2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP depthwise convolution function
        return self.depthwise_conv2d.depthwise_conv2d_hip(x, self.weight, self.stride, self.padding)