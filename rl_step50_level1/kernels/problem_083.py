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
    int kernel_size, int stride, int padding, int dilation, int groups) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int total_output_elements = N * C * H_out * W_out;

    if (idx < total_output_elements) {
        // Decompose idx into N, C, H_out, W_out coordinates
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / (W_out * H_out)) % C;
        int n = idx / (W_out * H_out * C);

        // Output tensor is NCHW format
        float* output_ptr = output + n * C * H_out * W_out + c * H_out * W_out + h_out * W_out + w_out;

        // Input tensor is NCHW format
        const float* input_ptr = input + n * C * H_in * W_in + c * H_in * W_in;

        // Weight tensor is CkHkWk format (for depthwise, C=groups, Hk=Wk=kernel_size)
        const float* weight_ptr = weight + c * kernel_size * kernel_size;

        // Calculate input window start
        int h_start = h_out * stride - padding;
        int w_start = w_out * stride - padding;

        float sum = 0.0f;
        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int h_in = h_start + kh * dilation;
                int w_in = w_start + kw * dilation;

                // Check bounds for input
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    // Input tensor is NCHW format
                    float input_val = input_ptr[h_in * W_in + w_in];
                    // Weight tensor is CkHkWk format
                    float weight_val = weight_ptr[kh * kernel_size + kw];
                    sum += input_val * weight_val;
                }
            }
        }
        *output_ptr = sum;
    }
}

torch::Tensor depthwise_conv2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output dimensions based on PyTorch's conv2d formula
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Create output tensor with the same options (dtype, device) as input
    auto output = torch::zeros({N, C, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    depthwise_conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        kernel_size, stride, padding, dilation, groups);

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
    def __init__(self, in_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the depthwise convolution
        # PyTorch's nn.Conv2d initializes weights using kaiming_uniform_ by default
        self.weight = nn.Parameter(torch.empty(in_channels, kernel_size, 1))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if bias:
            self.bias = nn.Parameter(torch.empty(in_channels))
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.bias = None
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = in_channels # For depthwise, groups = in_channels
        self.depthwise_conv2d = depthwise_conv2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP depthwise convolution kernel
        output = self.depthwise_conv2d.depthwise_conv2d_hip(
            x,
            self.weight,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.groups
        )
        if self.bias is not None:
            # Add bias if it exists. PyTorch's nn.Conv2d adds bias per output channel.
            # For depthwise, output channels = in_channels, so we can add it directly.
            output = output + self.bias.view(1, -1, 1, 1)
        return output

# Test code
batch_size = 64
in_channels = 8
kernel_size = 3
width = 512
height = 512
stride = 1
padding = 0
dilation = 1

def get_inputs():
    x = torch.rand(batch_size, in_channels, height, width)
    return [x]

def get_init_inputs():
    return [in_channels, kernel_size, stride, padding, dilation]