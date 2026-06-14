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
    int C_out, int K_d, int K_h, int K_w,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int D_d, int D_h, int D_w) {

    // Calculate global index for the current output element
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;

    // Check bounds for output dimensions
    if (w_out < W_in * S_w - 2 * P_w && h_out < H_in * S_h - 2 * P_h && d_out < D_in * S_d - 2 * P_d) {
        // Initialize accumulator for the output element
        float sum = 0.0f;

        // Iterate over input channels
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Iterate over kernel dimensions
            for (int k_d = 0; k_d < K_d; ++k_d) {
                for (int k_h = 0; k_h < K_h; ++k_h) {
                    for (int k_w = 0; k_w < K_w; ++k_w) {
                        // Calculate input spatial coordinates (d_in, h_in, w_in)
                        // using the transposed convolution formula:
                        // input_dim = output_dim - kernel_dim + 2 * padding / stride
                        int w_in = (w_out - k_w * D_w) / S_w;
                        int h_in = (h_out - k_h * D_h) / S_h;
                        int d_in = (d_out - k_d * D_d) / S_d;

                        // Check bounds for input spatial coordinates
                        if (w_in >= 0 && w_in < W_in && h_in >= 0 && h_in < H_in && d_in >= 0 && d_in < D_in) {
                            // Calculate linear indices for input, weight, and output
                            int input_idx = c_in * D_in * H_in * W_in + d_in * H_in * W_in + h_in * W_in + w_in;
                            int weight_idx = c_in * C_out * K_d * K_h * K_w + c_out * K_d * K_h * K_w + k_d * K_h * K_w + k_h * K_w + k_w;
                            int output_idx = c_out * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;

                            // Perform element-wise multiplication and accumulate
                            sum += input[input_idx] * weight[weight_idx];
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
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0) / C_in; // Calculate output channels
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    // Calculate output spatial dimensions using the transposed convolution formula
    int D_out = (D_in - 1) * stride_d - 2 * padding_d + dilation_d * (K_d - 1) + 1;
    int H_out = (H_in - 1) * stride_h - 2 * padding_h + dilation_h * (K_h - 1) + 1;
    int W_out = (W_in - 1) * stride_w - 2 * padding_w + dilation_w * (K_w - 1) + 1;

    // Create the output tensor with the calculated shape and options (dtype, device) from the input
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    // Using a 3D block of 4x4x4 threads (64 threads per block) is a common optimization
    dim3 block_size(4, 4, 4); 
    // Calculate grid dimensions to cover all output elements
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
        C_out, K_d, K_h, K_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the transposed convolution
        # PyTorch's nn.ConvTranspose3d creates a weight tensor of shape (in_channels, out_channels, kernel_size, kernel_size, kernel_size)
        # For our custom kernel, we need it in the format (out_channels, in_channels, kernel_size, kernel_size, kernel_size)
        # So, we create it with (out_channels, in_channels, ...) and then permute it to (in_channels, out_channels, ...)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        self.weight = self.weight.permute(1, 0, 2, 3, 4) # Permute to (in_channels, out_channels, K_d, K_h, K_w)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.bias = bias # Note: The custom kernel does not support bias. If bias is True, it will be ignored.
        self.conv_transpose3d = conv_transpose3d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for transposed convolution
        # The weight tensor is already in the correct format (in_channels, out_channels, ...)
        return self.conv_transpose3d.conv_transpose3d_hip(
            x,
            self.weight,
            self.stride,
            self.stride,
            self.stride,
            self.padding,
            self.padding,
            self.padding,
            self.dilation,
            self.dilation,
            self.dilation
        )