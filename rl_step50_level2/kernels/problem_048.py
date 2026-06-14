import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_scaling_tanh_multiply_sigmoid_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, tanhf

__global__ void conv3d_scaling_tanh_multiply_sigmoid_kernel(
    const float* conv_out_ptr,
    const float* scaling_factor_ptr,
    const float* bias_ptr,
    float* output_ptr,
    int N, int C, int D, int H, int W) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        // Calculate the flattened index for NCDHW format
        int w_idx = idx % W;
        int h_idx = (idx / W) % H;
        int d_idx = (idx / (W * H)) % D;
        int c_idx = (idx / (W * H * D)) % C;
        int n_idx = idx / (W * H * D * C);

        // Calculate the flattened index for NCDHW format for scaling_factor and bias (C, 1, 1, 1)
        int sf_idx = c_idx;

        float conv_out_val = conv_out_ptr[idx];
        
        // x = x * scaling_factor
        float scaled_val = conv_out_val * scaling_factor_ptr[sf_idx];
        
        // x = torch.tanh(x)
        float tanh_val = tanhf(scaled_val);
        
        // x = x * bias
        float multiplied_val = tanh_val * bias_ptr[sf_idx];
        
        // x = torch.sigmoid(x)
        float sigmoid_val = 1.0f / (1.0f + expf(-multiplied_val));
        
        output_ptr[idx] = sigmoid_val;
    }
}

torch::Tensor conv3d_scaling_tanh_multiply_sigmoid_hip(
    torch::Tensor conv_out,
    torch::Tensor scaling_factor,
    torch::Tensor bias) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    scaling_factor = scaling_factor.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty_like(conv_out);

    const int block_size = 256;
    const int total_elements = N * C * D * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv3d_scaling_tanh_multiply_sigmoid_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),
        scaling_factor.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

conv3d_scaling_tanh_multiply_sigmoid = load_inline(
    name="conv3d_scaling_tanh_multiply_sigmoid",
    cpp_sources=conv3d_scaling_tanh_multiply_sigmoid_cpp_source,
    functions=["conv3d_scaling_tanh_multiply_sigmoid_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a 3D convolution, then a fused sequence of scaling, tanh, multiplication, and sigmoid activations
    using a custom HIP kernel for improved performance on AMD GPUs."""
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor_val, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        
        # Initialize the scaling_factor parameter and move it to the GPU
        # The problem statement has `scaling_factor` as a parameter of shape `bias_shape`,
        # and it's used as a scalar multiplier per channel in the kernel.
        # We'll create a tensor of shape (out_channels, 1, 1, 1) and fill it with the provided scalar value.
        self.scaling_factor = nn.Parameter(torch.full(bias_shape, scaling_factor_val)).cuda()
        
        # Initialize the bias parameter and move it to the GPU
        # This is also of shape (out_channels, 1, 1, 1) and will be used as a scalar multiplier per channel.
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_op = conv3d_scaling_tanh_multiply_sigmoid

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for scaling, tanh, multiplication, and sigmoid
        # The kernel expects NCDHW format for all input and output tensors.
        # The scaling_factor and bias tensors are (C, 1, 1, 1), which is correctly handled by the kernel logic.
        x = self.fused_op.conv3d_scaling_tanh_multiply_sigmoid_hip(x, self.scaling_factor, self.bias)
        
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 64, 64
kernel_size = 3
scaling_factor_val = 2 # This is a scalar value, not a tensor shape
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, scaling_factor_val, bias_shape]