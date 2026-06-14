import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void conv_transpose1d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int L_in,
    int C_out, int K, int L_out,
    int stride, int padding, int dilation) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int output_start_idx = n_idx * C_out * L_out + c_out_idx * L_out;

        for (int l_out_idx = 0; l_out_idx < L_out; ++l_out_idx) {
            float sum = 0.0f;
            for (int k_idx = 0; k_idx < K; ++k_idx) {
                int c_in_idx = k_idx % C_in; // Assuming groups=1 for simplicity
                int input_l_idx = (l_out_idx - k_idx * dilation + padding * stride) / stride;

                if (input_l_idx >= 0 && input_l_idx < L_in) {
                    int input_idx = n_idx * C_in * L_in + c_in_idx * L_in + input_l_idx;
                    int weight_idx = c_out_idx * C_in * K + k_idx * C_in + c_in_idx;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
            output[output_start_idx + l_out_idx] = sum;
        }
    }
}

torch::Tensor conv_transpose1d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int L_in = input.size(2);

    int C_out = weight.size(0);
    int K = weight.size(2); // Kernel size

    // Calculate output length using PyTorch's formula for transposed conv
    int L_out = (L_in - 1) * stride - 2 * padding + dilation * (K - 1) + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, L_out}, input.options());

    // Get raw pointers to tensor data
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    // Define grid and block dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    dim3 grid_dim((L_out + block_size - 1) / block_size, C_out);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_transpose1d_kernel,
                       grid_dim,
                       block_size,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input_ptr, weight_ptr, output_ptr,
                       N, C_in, L_in, C_out, K, L_out,
                       stride, padding, dilation);

    return output;
}
"""

conv_transpose1d = load_inline(
    name="conv_transpose1d",
    cpp_sources=conv_transpose1d_cpp_source,
    functions=["conv_transpose1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        self.conv1d_transpose = nn.ConvTranspose1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, bias=bias)
        
        # Store the weight tensor for the custom kernel
        self.weight_tensor = self.conv1d_transpose.weight
        self.stride = stride
        self.padding = padding
        self.dilation = dilation

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the transposed convolution
        return conv_transpose1d.conv_transpose1d_hip(x, self.weight_tensor, self.stride, self.padding, self.dilation)