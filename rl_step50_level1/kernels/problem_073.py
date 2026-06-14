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
    int kernel_size, int stride, int padding, int groups) {

    // Calculate global index for the current output element
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;

    // Check bounds for output dimensions
    if (w_out < W_out && h_out < H_out && d_out < D_out) {
        // Initialize accumulator for the output element
        float sum = 0.0f;

        // Calculate input spatial coordinates corresponding to the current output element
        // For transposed convolution, the input coordinates are calculated by reversing
        // the stride and subtracting padding.
        int w_in = w_out / stride - padding;
        int h_in = h_out / stride - padding;
        int d_in = d_out / stride - padding;

        // Iterate over input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Calculate the group index for the current input channel
            int group_idx_in = c_in / (C_in / groups);

            // Iterate over output channels (C_out)
            for (int c_out = 0; c_out < C_out; ++c_out) {
                // Calculate the group index for the current output channel
                int group_idx_out = c_out / (C_out / groups);

                // Check if the input and output channels belong to the same group
                if (group_idx_in == group_idx_out) {
                    // Iterate over kernel dimensions (kernel_size)
                    for (int k_d = 0; k_d < kernel_size; ++k_d) {
                        for (int k_h = 0; k_h < kernel_size; ++k_h) {
                            for (int k_w = 0; k_w < kernel_size; ++k_w) {
                                // Calculate the input spatial coordinates for the current kernel element
                                int w_kernel = w_in + k_w;
                                int h_kernel = h_in + k_h;
                                int d_kernel = d_in + k_d;

                                // Check bounds for input dimensions
                                if (w_kernel >= 0 && w_kernel < W_in &&
                                    h_kernel >= 0 && h_kernel < H_in &&
                                    d_kernel >= 0 && d_kernel < D_in) {
                                    
                                    // Calculate flattened indices for input, weight, and output tensors
                                    // Input: NCDHW format
                                    int input_idx = c_in * D_in * H_in * W_in +
                                                     d_kernel * H_in * W_in +
                                                     h_kernel * W_in +
                                                     w_kernel;

                                    // Weight: C_outC_inKDKHKGW format (PyTorch's default for conv_transpose3d)
                                    // For grouped convolutions, the weight tensor is effectively
                                    // (groups, C_out/groups, C_in/groups, K, K, K)
                                    int weight_idx = c_out * (C_in / groups) * kernel_size * kernel_size * kernel_size +
                                                     c_in * kernel_size * kernel_size * kernel_size +
                                                     k_d * kernel_size * kernel_size +
                                                     k_h * kernel_size +
                                                     k_w;

                                    // Output: NCDHW format
                                    int output_idx = c_out * D_out * H_out * W_out +
                                                     d_out * H_out * W_out +
                                                     h_out * W_out +
                                                     w_out;

                                    // Perform the element-wise multiplication and accumulate
                                    sum += input[input_idx] * weight[weight_idx];
                                }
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
    int groups) {

    // Ensure tensors are on the HIP device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Get dimensions from the weight tensor
    int C_out = weight.size(0);
    int kernel_size_weight = weight.size(2); // Assuming square kernel, all dimensions are the same

    // Calculate output dimensions based on the transposed convolution formula:
    // output_dim = stride * input_dim - 2 * padding + kernel_size
    int D_out = stride * D_in - 2 * padding + kernel_size;
    int H_out = stride * H_in - 2 * padding + kernel_size;
    int W_out = stride * W_in - 2 * padding + kernel_size;

    // Create an empty output tensor on the HIP device with the calculated shape and data type
    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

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
        C_out, D_out, H_out, W_out,
        kernel_size, stride, padding, groups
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
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, output_padding: int = 0, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the custom HIP transposed convolution module
        self.conv_transpose3d_hip = conv_transpose3d
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.groups = groups

        # Create a weight tensor for the transposed convolution
        # The weight tensor shape for conv_transpose3d_hip is (C_out, C_in, K, K, K)
        # For grouped convolutions, C_in is divided by the number of groups
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size, kernel_size))

        # If bias is True, create a bias tensor
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP transposed convolution kernel
        output = self.conv_transpose3d_hip.conv_transpose3d_hip(
            x,
            self.weight,
            self.kernel_size,
            self.stride,
            self.padding,
            self.groups
        )

        # If bias is present, add it to the output
        if self.bias is not None:
            # Bias needs to be broadcasted across the spatial and batch dimensions
            # PyTorch's broadcasting rules make this a simple element-wise addition
            output = output + self.bias.view(1, -1, 1, 1, 1)

        return output

# Test code
batch_size = 4
in_channels = 32
out_channels = 32
kernel_size = 3
depth = 32
height = 64
width = 128
stride = 2
padding = 1
groups = 4

def get_inputs():
    x = torch.rand(batch_size, in_channels, depth, height, width)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, groups]