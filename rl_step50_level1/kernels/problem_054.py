import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_square_kernel_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv3d_square_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int K, int S, int P, int D, int G) {

    // Calculate global index for the current output element
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;
    int c_out = blockIdx.w * blockDim.w + threadIdx.w;
    int n = blockIdx.v * blockDim.v + threadIdx.v;

    // Check bounds for output dimensions
    if (n < N && c_out < C_out && d_out < D_in && h_out < H_in && w_out < W_in) {
        // Calculate input dimensions for the current output element
        int d_in_start = d_out * S - P;
        int h_in_start = h_out * S - P;
        int w_in_start = w_out * S - P;

        // Iterate over the kernel depth, height, and width
        for (int k_d = 0; k_d < K; ++k_d) {
            for (int k_h = 0; k_h < K; ++k_h) {
                for (int k_w = 0; k_w < K; ++k_w) {
                    // Calculate input coordinates for the current kernel element
                    int d_in = d_in_start + k_d * D;
                    int h_in = h_in_start + k_h * D;
                    int w_in = w_in_start + k_w * D;

                    // Check bounds for input dimensions
                    if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        // Calculate linear indices for input, weight, and output
                        int input_idx = n * (C_in * D_in * H_in * W_in) +
                                         c_out * (D_in * H_in * W_in) +
                                         d_out * (H_in * W_in) +
                                         h_out * W_in + w_out;
                        int weight_idx = c_out * (C_in * K * K * K) +
                                         c_in * (K * K * K) +
                                         k_d * (K * K) +
                                         k_h * K + k_w;
                        int output_idx = n * (C_out * D_in * H_in * W_in) +
                                         c_out * (D_in * H_in * W_in) +
                                         d_out * (H_in * W_in) +
                                         h_out * W_in + w_out;

                        // Perform the convolution operation
                        output[output_idx] += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
    }
}

torch::Tensor conv3d_square_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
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
    int K = weight.size(2); // Assuming square kernel (K, K, K)

    // Calculate output dimensions based on PyTorch's conv3d formula
    int D_out = (D_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (K - 1) - 1) / stride + 1;

    // Create output tensor with the calculated dimensions
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    // Using a 5D block (w, h, d, c, n) for efficient memory access
    dim3 block_size(4, 4, 4, 4, 4); // Example block size, can be tuned
    dim3 grid_size(
        (W_out + block_size.x - 1) / block_size.x,
        (H_out + block_size.y - 1) / block_size.y,
        (D_out + block_size.z - 1) / block_size.z,
        (C_out + block_size.w - 1) / block_size.w,
        (N + block_size.v - 1) / block_size.v
    );

    // Launch the HIP kernel
    conv3d_square_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, K, stride, padding, dilation, groups
    );

    return output;
}
"""

conv3d_square = load_inline(
    name="conv3d_square",
    cpp_sources=conv3d_square_kernel_cpp_source,
    functions=["conv3d_square_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the custom kernel
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size, kernel_size, kernel_size))
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        if self.bias:
            self.bias_param = nn.Parameter(torch.randn(out_channels))
        self.conv3d_square = conv3d_square

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the 3D convolution
        output = self.conv3d_square.conv3d_square_hip(x, self.weight, self.stride, self.padding, self.dilation, self.groups)
        
        # If bias is enabled, add the bias tensor
        if self.bias:
            # Assuming bias is to be added per channel, and output shape is (N, C, D, H, W)
            for c in range(output.size(1)):
                output[:, c, :, :, :] += self.bias_param[c]
        
        return output

# Test code
batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = 3
depth = 64
width = 64
height = 64

def get_inputs():
    x = torch.rand(batch_size, in_channels, depth, width, height)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization