import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <vector>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int K, int S, int P, int OP, int D) {

    // Calculate global index for the output tensor
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the output tensor
    int total_output_elements = N * C_out * (D_in * S - P + OP) * (H_in * S - P + OP) * (W_in * S - P + OP);

    if (n_idx < total_output_elements) {
        // Decompose the linear index 'n_idx' into 5D coordinates for the output tensor
        int w_out = n_idx % (W_in * S - P + OP);
        int h_out = (n_idx / (W_in * S - P + OP)) % (H_in * S - P + OP);
        int d_out = (n_idx / ((W_in * S - P + OP) * (H_in * S - P + OP))) % (D_in * S - P + OP);
        int c_out = (n_idx / ((W_in * S - P + OP) * (H_in * S - P + OP) * (D_in * S - P + OP))) % C_out;
        int n = n_idx / (C_out * (D_in * S - P + OP) * (H_in * S - P + OP) * (W_in * S - P + OP));

        float sum = 0.0f;
        // Iterate over the input tensor dimensions
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int d_in = 0; d_in < D_in; ++d_in) {
                for (int h_in = 0; h_in < H_in; ++h_in) {
                    for (int w_in = 0; w_in < W_in; ++w_in) {
                        // Calculate corresponding input indices based on transposed convolution formula
                        int d_calc = d_out - OP + (d_in - P) * D;
                        int h_calc = h_out - OP + (h_in - P) * D;
                        int w_calc = w_out - OP + (w_in - P) * D;

                        // Check bounds for input tensor
                        if (d_calc >= 0 && d_calc < D_in && h_calc >= 0 && h_calc < H_in && w_calc >= 0 && w_calc < W_in) {
                            // Access input[n][c_in][d_in][h_in][w_in]
                            float input_val = input[n * C_in * D_in * H_in * W_in +
                                                   c_in * D_in * H_in * W_in +
                                                   d_in * H_in * W_in +
                                                   h_in * W_in +
                                                   w_in];

                            // Access weight[c_out][c_in][k_d][k_h][k_w]
                            // Since K is square, k_d, k_h, k_w range from 0 to K-1
                            float weight_val = weight[c_out * C_in * K * K * K +
                                                     c_in * K * K * K +
                                                     0 * K * K + // k_d
                                                     0 * K +     // k_h
                                                     0];         // k_w

                            sum += input_val * weight_val;
                        }
                    }
                }
            }
        }
        // Store the result in the output tensor
        output[n * C_out * (D_in * S - P + OP) * (H_in * S - P + OP) * (W_in * S - P + OP) +
               c_out * (D_in * S - P + OP) * (H_in * S - P + OP) * (W_in * S - P + OP) +
               d_out * (H_in * S - P + OP) * (W_in * S - P + OP) +
               h_out * (W_in * S - P + OP) +
               w_out] = sum;
    }
}

torch::Tensor conv_transpose3d_hip(torch::Tensor input, torch::Tensor weight, int stride, int padding, int output_padding, int dilation) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel, KxKxK

    // Calculate output dimensions based on transposed convolution formula
    int D_out = D_in * stride - padding + output_padding;
    int H_out = H_in * stride - padding + output_padding;
    int W_out = W_in * stride - padding + output_padding;

    // Create an empty output tensor on the same device as input
    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_output_elements = N * C_out * D_out * H_out * W_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    hipLaunchKernelGGL(conv_transpose3d_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, K, stride, padding, output_padding, dilation);

    return output;
}
"""

conv_transpose3d = load_inline(
    name="conv_transpose3d",
    cpp_sources=conv_transpose3d_cpp_source,
    functions=["conv_transpose3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, 
                 dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the original PyTorch layer to extract weights and other parameters
        self.conv_transpose3d_pytorch = nn.ConvTranspose3d(in_channels, out_channels, (kernel_size, kernel_size, kernel_size), 
                                                           stride=stride, padding=padding, output_padding=output_padding, 
                                                           dilation=dilation, groups=groups, bias=bias)
        
        # Load the custom HIP kernel
        self.conv_transpose3d_hip_func = conv_transpose3d.conv_transpose3d_hip
        
        # Store the weights from the PyTorch layer for use in the custom kernel
        self.weight = self.conv_transpose3d_pytorch.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel function
        return self.conv_transpose3d_hip_func(
            x,
            self.weight,
            self.conv_transpose3d_pytorch.stride[0], # Assuming stride is the same for all dimensions
            self.conv_transpose3d_pytorch.padding[0], # Assuming padding is the same for all dimensions
            self.conv_transpose3d_pytorch.output_padding[0], # Assuming output_padding is the same for all dimensions
            self.conv_transpose3d_pytorch.dilation[0] # Assuming dilation is the same for all dimensions
        )