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
    int H_out, int W_out,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C * H_out * W_out;

    if (idx < total_elements_out) {
        // Decompose idx into N, C, H_out, W_out
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / (W_out * H_out)) % C;
        int n = idx / (W_out * H_out * C);

        float sum = 0.0f;
        // Calculate input window for the current output pixel
        int h_start = h_out * stride_h - padding_h;
        int w_start = w_out * stride_w - padding_w;

        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int h_in = h_start + kh * dilation_h;
                int w_in = w_start + kw * dilation_w;

                // Check bounds for input
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    // Calculate linear index for input (NCHW format)
                    int input_idx = n * (C * H_in * W_in) + c * (H_in * W_in) + h_in * W_in + w_in;
                    // Calculate linear index for weight (CkHkWk format)
                    int weight_idx = c * (kernel_h * kernel_w) + kh * kernel_w + kw;
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }
        // Calculate linear index for output (NCHW format)
        int output_idx = n * (C * H_out * W_out) + c * (H_out * W_out) + h_out * W_out + w_out;
        output[output_idx] = sum;
    }
}

torch::Tensor depthwise_conv2d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_h, int kernel_w,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w) {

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
    // L_out = floor((L_in + 2*padding - dilation*(kernel-1) - 1)/stride) + 1
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_w - 1) - 1) / stride_w + 1;

    // Create output tensor with the same options (dtype, device) as input
    auto output = torch::zeros({N, C, H_out, W_out}, input.options());

    const int block_size = 256;
    const int total_elements_out = N * C * H_out * W_out;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    depthwise_conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_h, kernel_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w);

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
    def __init__(self, in_channels: int, out_channels: int, kernel_size_h: int, kernel_size_w: int, stride_h: int = 1, stride_w: int = 1, padding_h: int = 0, padding_w: int = 0, dilation_h: int = 1, dilation_w: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the depthwise convolution
        # PyTorch's nn.Conv2d initializes weights using kaiming_uniform_ by default
        self.weight = nn.Parameter(torch.empty(in_channels, 1, kernel_size_h, kernel_size_w))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        
        # Store other parameters for the custom kernel
        self.kernel_h = kernel_size_h
        self.kernel_w = kernel_size_w
        self.stride_h = stride_h
        self.stride_w = stride_w
        self.padding_h = padding_h
        self.padding_w = padding_w
        self.dilation_h = dilation_h
        self.dilation_w = dilation_w
        self.groups = groups
        self.bias = bias
        
        # The custom kernel only supports groups=in_channels for depthwise convolutions
        # PyTorch's nn.Conv2d also checks this and raises an error if not met
        if groups != in_channels:
            raise ValueError("For depthwise convolution, groups must equal in_channels.")
        
        # If bias is True, initialize the bias tensor
        if bias:
            self.bias_param = nn.Parameter(torch.empty(in_channels))
            fan_in = kernel_size_h * kernel_size_w * in_channels
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias_param, -bound, bound)
        else:
            self.bias_param = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for depthwise convolution
        output = depthwise_conv2d.depthwise_conv2d_hip(
            x,
            self.weight,
            self.kernel_h,
            self.kernel_w,
            self.stride_h,
            self.stride_w,
            self.padding_h,
            self.padding_w,
            self.dilation_h,
            self.dilation_w
        )
        
        # If bias is enabled, add the bias tensor to the output
        if self.bias_param is not None:
            # PyTorch's nn.Conv2d adds bias per channel, so we need to broadcast it
            # The output shape is (N, C, H, W), and bias is (C)
            # We need to add bias to each channel slice (N, 1, H, W)
            for c in range(output.size(1)):
                output[:, c, :, :] += self.bias_param[c]
        
        return output