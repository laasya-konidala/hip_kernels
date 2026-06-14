import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For floorf

// Helper function to calculate output dimensions
void calculate_output_dims(int N, int C_in, int H_in, int W_in,
                           int C_out, int K, int S, int P, int D,
                           int& H_out, int& W_out) {
    H_out = static_cast<int>(std::floor(static_cast<float>(H_in + 2 * P - D * (K - 1) - 1) / S)) + 1;
    W_out = static_cast<int>(std::floor(static_cast<float>(W_in + 2 * P - D * (K - 1) - 1) / S)) + 1;
}

__global__ void conv2d_kernel(const float* input, const float* weight, float* output,
                             int N, int C_in, int H_in, int W_in,
                             int C_out, int K, int S, int P, int D) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int H_out, W_out;
        calculate_output_dims(N, C_in, H_in, W_in, C_out, K, S, P, D, H_out, W_out);

        for (int h_out_idx = threadIdx.x; h_out_idx < H_out; h_out_idx += blockDim.x) {
            for (int w_out_idx = threadIdx.y; w_out_idx < W_out; w_out_idx += blockDim.y) {
                float sum = 0.0f;
                int c_in_group = c_out_idx % C_in;

                for (int k_h = 0; k_h < K; ++k_h) {
                    for (int k_w = 0; k_w < K; ++k_w) {
                        int h_in_idx = h_out_idx * S - P + k_h * D;
                        int w_in_idx = w_out_idx * S - P + k_w * D;

                        if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                            int input_idx = n_idx * C_in * H_in * W_in +
                                            c_in_group * H_in * W_in +
                                            h_in_idx * W_in + w_in_idx;
                            int weight_idx = c_out_idx * C_in * K * K +
                                             c_in_group * K * K +
                                             k_h * K + k_w;
                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
                int output_idx = n_idx * C_out * H_out * W_out +
                                 c_out_idx * H_out * W_out +
                                 h_out_idx * W_out + w_out_idx;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv2d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride, int padding, int dilation) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Get weight dimensions
    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel (K, K)
    int groups = C_out / C_in;

    // Calculate output dimensions
    int H_out, W_out;
    calculate_output_dims(N, C_in, H_in, W_in, C_out, K, stride, padding, dilation, H_out, W_out);

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 16; // Threads per block in X dimension
    const int block_size_y = 16; // Threads per block in Y dimension
    dim3 threads(block_size_x, block_size_y);
    dim3 blocks(N, C_out);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv2d_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, H_in, W_in,
                       C_out, K, stride, padding, dilation);

    return output;
}
"""

conv2d = load_inline(
    name="conv2d",
    cpp_sources=conv2d_cpp_source,
    functions=["conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv2d = nn.Conv2d(in_channels, out_channels, (kernel_size, kernel_size), stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias).cuda()
        
        # Extract weight and bias (if exists) for the custom kernel
        self.weight = self.conv2d.weight
        if bias:
            self.bias = self.conv2d.bias
        else:
            self.bias = None
        
        # Store the custom HIP function
        self.conv2d_op = conv2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU
        if not x.is_cuda:
            x = x.cuda()

        # Call the custom HIP convolution kernel
        output = self.conv2d_op.conv2d_hip(x, self.weight, self.conv2d.stride[0], self.conv2d.padding[0], self.conv2d.dilation[0])

        # If bias is present, add it
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1)

        return output