import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_subtract_tanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void conv_transpose_subtract_tanh_kernel(const float* input, const float* bias, float* output, int N, int C, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate NCHW indices from flattened index
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (W * H * C);

        // Calculate flattened index for bias (which has shape (C, 1, 1))
        // Since it's 1x1 spatially, the H and W dimensions are effectively 0 for indexing
        int bias_idx = c;

        float val = input[idx];
        val = val - bias[bias_idx];
        val = tanhf(val); // Use tanhf for float
        output[idx] = val;
    }
}

torch::Tensor conv_transpose_subtract_tanh_hip(torch::Tensor input, torch::Tensor bias) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensor
    // Expected shape of input: (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_subtract_tanh_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        bias.data_ptr<float>(),      // Pointer to bias data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, H, W                   // Dimensions passed to the kernel
    );

    return output;
}
"""

conv_transpose_subtract_tanh = load_inline(
    name="conv_transpose_subtract_tanh",
    cpp_sources=conv_transpose_subtract_tanh_cpp_source,
    functions=["conv_transpose_subtract_tanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a transposed convolution, then a fused
    element-wise subtraction of a bias term and tanh activation using a custom HIP kernel.
    """
    def __init__(self, in_channels, out_channels, kernel_size, bias_shape, stride=2, padding=1, output_padding=1):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_subtract_tanh_op = conv_transpose_subtract_tanh

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Call the fused HIP kernel for subtraction and tanh activation
        # The bias tensor has shape (C, 1, 1), which matches the expected shape for broadcasting
        # in the kernel (it's indexed only by channel).
        x = self.fused_subtract_tanh_op.conv_transpose_subtract_tanh_hip(x, self.bias)
        
        return x