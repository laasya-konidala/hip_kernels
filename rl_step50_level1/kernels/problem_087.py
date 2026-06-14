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

__global__ void pointwise_conv2d_kernel(const float* input, const float* weight, float* output,
                                       int N, int C_in, int H_in, int W_in,
                                       int C_out, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C_out * H_out * W_out;

    if (idx < total_elements_out) {
        // Decompose idx into N, C_out, H_out, W_out coordinates
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c_out = (idx / (W_out * H_out)) % C_out;
        int n = idx / (W_out * H_out * C_out);

        // Output tensor is NCHW format
        float* out_ptr = output + n * C_out * H_out * W_out + c_out * H_out * W_out + h_out * W_out + w_out;

        // Input tensor is NCHW format
        const float* in_ptr = input + n * C_in * H_in * W_in;

        // Weight tensor is C_out x C_in x 1 x 1 (pointwise conv, kernel_size=1)
        const float* weight_ptr = weight + c_out * C_in;

        float sum = 0.0f;
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Access input channel c_in at (h_out, w_out)
            float in_val = in_ptr[c_in * H_in * W_in + h_out * W_in + w_out];
            // Access weight for output channel c_out and input channel c_in
            float weight_val = weight_ptr[c_in];
            sum += in_val * weight_val;
        }
        *out_ptr = sum;
    }
}

torch::Tensor pointwise_conv2d_hip(torch::Tensor input, torch::Tensor weight) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    // Input tensor shape: (N, C_in, H_in, W_in)
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Weight tensor shape: (C_out, C_in, 1, 1)
    int C_out = weight.size(0);
    // int C_in_weight = weight.size(1); // This should match C_in
    // int H_kernel = weight.size(2);    // This should be 1 for pointwise conv
    // int W_kernel = weight.size(3);    // This should be 1 for pointwise conv

    // Output dimensions for a pointwise convolution (kernel_size=1, stride=1, padding=0)
    // are the same as input dimensions: (N, C_out, H_in, W_in)
    int H_out = H_in;
    int W_out = W_in;

    // Create the output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Calculate kernel launch parameters
    const int block_size = 256;
    const int total_output_elements = N * C_out * H_out * W_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    pointwise_conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Input data pointer
        weight.data_ptr<float>(),    // Weight data pointer
        output.data_ptr<float>(),    // Output data pointer
        N, C_in, H_in, W_in,         // Input dimensions
        C_out, H_out, W_out          // Output dimensions
    );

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
    """Performs a pointwise 2D convolution operation using a custom HIP kernel."""
    def __init__(self, in_channels: int, out_channels: int, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the pointwise convolution
        # PyTorch's nn.Conv2d with kernel_size=1, stride=1, padding=0 creates a (out_channels, in_channels, 1, 1) weight tensor
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, 1, 1))
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        self.pointwise_conv2d = pointwise_conv2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU before calling the HIP kernel
        if not x.is_cuda:
            x = x.cuda()

        # Call the custom HIP kernel for pointwise convolution
        # The weight tensor (C_out, C_in, 1, 1) is passed as is to the kernel
        output = self.pointwise_conv2d.pointwise_conv2d_hip(x, self.weight)

        # If bias is enabled, add the bias tensor to the output
        if self.bias is not None:
            # The bias tensor is (out_channels), it needs to be broadcasted to (N, C_out, H, W)
            # PyTorch's broadcasting rules allow adding (C_out) to (N, C_out, H, W)
            output = output + self.bias.view(1, -1, 1, 1)

        return output

# Test code
batch_size = 16
in_channels = 64
out_channels = 128
width = 1024
height = 1024

def get_inputs():
    x = torch.rand(batch_size, in_channels, height, width)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels]