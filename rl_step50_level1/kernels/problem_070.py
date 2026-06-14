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

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int output_padding, int dilation, int groups) {

    // Calculate global index for the current output element
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;

    // Check bounds for output dimensions
    if (w_out < W_out && h_out < H_out && d_out < D_out) {
        // Initialize sum for the current output element
        float sum = 0.0f;

        // Calculate input dimensions based on output dimensions and transposed convolution parameters
        int w_in = (w_out - output_padding) / stride;
        int h_in = (h_out - output_padding) / stride;
        int d_in = (d_out - output_padding) / stride;

        // Iterate over input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Iterate over output channels (C_out)
            for (int c_out = 0; c_out < C_out; ++c_out) {
                // Iterate over kernel dimensions (kernel_size)
                for (int k_d = 0; k_d < kernel_size; ++k_d) {
                    for (int k_h = 0; k_h < kernel_size; ++k_h) {
                        for (int k_w = 0; k_w < kernel_size; ++k_w) {
                            // Calculate input coordinates for the current kernel element
                            int w_in_k = w_in + k_w * dilation;
                            int h_in_k = h_in + k_h * dilation;
                            int d_in_k = d_in + k_d * dilation;

                            // Check bounds for input dimensions
                            if (w_in_k >= 0 && w_in_k < W_in &&
                                h_in_k >= 0 && h_in_k < H_in &&
                                d_in_k >= 0 && d_in_k < D_in) {
                                
                                // Calculate flattened indices for input, weight, and output
                                int input_idx = c_in * D_in * H_in * W_in + d_in_k * H_in * W_in + h_in_k * W_in + w_in_k;
                                int weight_idx = c_out * C_in * kernel_size * kernel_size * kernel_size +
                                                 c_in * kernel_size * kernel_size * kernel_size +
                                                 k_d * kernel_size * kernel_size + k_h * kernel_size + k_w;
                                int output_idx = c_out * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;

                                // Perform element-wise multiplication and accumulate
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
            }
        }
        // Store the accumulated sum in the output tensor
        output[output_idx] = sum;
    }
}

torch::Tensor conv_transpose3d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding,
    int output_padding,
    int dilation,
    int groups) {

    // Ensure tensors are on the CUDA device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Get weight dimensions
    int C_out = weight.size(0);
    int C_in_weight = weight.size(1);
    int kernel_size_weight = weight.size(2);

    // Validate dimensions and parameters
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on CUDA device.");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type.");
    TORCH_CHECK(weight.is_floating_point(), "Weight tensor must be a floating-point type.");
    TORCH_CHECK(C_in_weight == C_in, "Input channels (C_in) mismatch between input and weight tensors.");
    TORCH_CHECK(kernel_size_weight == kernel_size, "Kernel size mismatch between input and weight tensors.");
    TORCH_CHECK(groups == 1, "Groups other than 1 are not currently supported in this custom kernel.");
    TORCH_CHECK(dilation == 1, "Dilation other than 1 is not currently supported in this custom kernel.");

    // Calculate output dimensions based on transposed convolution formula
    int D_out = (D_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int H_out = (H_in - 1) * stride + kernel_size - 2 * padding + output_padding;
    int W_out = (W_in - 1) * stride + kernel_size - 2 * padding + output_padding;

    // Create an empty output tensor on the CUDA device with the calculated shape and data type
    torch::Tensor output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    dim3 block_size(8, 8, 8); // A common block size for 3D kernels
    dim3 grid_size(
        (W_out + block_size.x - 1) / block_size.x,
        (H_out + block_size.y - 1) / block_size.y,
        (D_out + block_size.z - 1) / block_size.z
    );

    // Launch the HIP kernel
    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, output_padding, dilation, groups
    );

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
        # Initialize the custom HIP function and store its parameters
        self.conv_transpose3d_hip = conv_transpose3d
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias

        # Create a weight tensor for the transposed convolution operation
        # The weight tensor has shape (out_channels, in_channels, kernel_size, kernel_size, kernel_size)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP transposed convolution function
        return self.conv_transpose3d_hip.conv_transpose3d_hip(
            x,
            self.weight,
            self.kernel_size,
            self.stride,
            self.padding,
            self.output_padding,
            self.dilation,
            self.groups
        )