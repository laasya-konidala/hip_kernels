import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_relu_bias_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_relu_bias_add_kernel(const float* input, const float* bias, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c = (idx / (H*W)) % C;
        int c_idx = (idx / (H * W)) % C;

        // Perform ReLU and Bias Add
        // ReLU: max(0, input)
        // Bias Add: output = input + bias[c_idx]
        float val = input[idx];
        if (val > 0) {
            output[idx] = val + bias[c_idx];
        } else {
            output[idx] = bias[c_idx];
        }
    }
}

torch::Tensor conv_relu_bias_add_hip(torch::Tensor input, torch::Tensor bias) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    bias = bias.contiguous();

    // Get dimensions of the input tensor (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an output tensor with the same shape and data type as the input
    auto output = torch::zeros_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_relu_bias_add_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        bias.data_ptr<float>(),      // Pointer to bias data (indexed by channel)
        output.data_ptr<float>(),    // Pointer to output data
        N, C, H, W                   // Dimensions passed to the kernel
    );

    return output;
}
"""

conv_relu_bias_add = load_inline(
    name="conv_relu_bias_add",
    cpp_sources=conv_relu_bias_add_cpp_source,
    functions=["conv_relu_bias_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        # Store a reference to the fused HIP operation
        self.fused_op = conv_relu_bias_add

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for ReLU and Bias Add
        # The bias tensor (C,1,1) is correctly handled by the kernel logic
        # which indexes its data_ptr based on the channel index.
        x = self.fused_op.conv_relu_bias_add_hip(x, self.bias)
        
        return x