import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

pointwise_conv2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void pointwise_conv2d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H, int W,
    int C_out) {

    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int total_output_elements = N * C_out * H * W;
        int current_output_idx = n_idx * C_out * H * W + c_out_idx * H * W;

        for (int h_idx = 0; h_idx < H; ++h_idx) {
            for (int w_idx = 0; w_idx < W; ++w_idx) {
                float sum = 0.0f;
                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    int input_idx = n_idx * C_in * H * W + c_in_idx * H * W + h_idx * W + w_idx;
                    int weight_idx = c_out_idx * C_in + c_in_idx;
                    sum += input[input_idx] * weight[weight_idx];
                }
                output[current_output_idx + h_idx * W + w_idx] = sum;
            }
        }
    }
}

torch::Tensor pointwise_conv2d_hip(torch::Tensor input, torch::Tensor weight) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C_in = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Get dimensions from the weight tensor
    int C_out = weight.size(0);
    int C_in_weight = weight.size(1);

    // Basic checks for tensor dimensions
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(weight.is_floating_point(), "Weight tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight tensor must be float32");
    TORCH_CHECK(C_in == C_in_weight, "Input channels must match weight input channels for pointwise conv");

    // Create the output tensor with the correct shape
    auto output = torch::empty({N, C_out, H, W}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 16; // Example block size, can be tuned
    const int block_size_y = 16; // Example block size, can be tuned
    dim3 blocks((N + block_size_x - 1) / block_size_x, (C_out + block_size_y - 1) / block_size_y);
    dim3 threads(block_size_x, block_size_y);

    // Launch the HIP kernel
    hipLaunchKernelGGL(pointwise_conv2d_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, H, W,
                       C_out);

    return output;
}
"""

pointwise_conv2d = load_inline(
    name="pointwise_conv2d",
    cpp_sources=pointwise_conv2d_cpp_source,
    functions=["pointwise_conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False) -> None:
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the pointwise convolution
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Move the weight tensor to the GPU if it's not already there
        if not self.weight.is_cuda:
            self.weight = self.weight.cuda()

        # Call the custom HIP kernel for pointwise convolution
        output = pointwise_conv2d.pointwise_conv2d_hip(x, self.weight)

        # Add bias if it exists
        if self.bias is not None:
            # Ensure bias is on the same device as output
            if not self.bias.is_cuda:
                self.bias = self.bias.cuda()
            # Reshape bias to (1, C_out, 1, 1) for broadcasting
            output = output + self.bias.view(1, -1, 1, 1)

        return output