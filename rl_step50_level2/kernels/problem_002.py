import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_bias_add_clamp_scaling_clamp_divide_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose_bias_add_clamp_scaling_clamp_divide_kernel(
    const float* input,
    const float* bias,
    float* output,
    int N, int C, int H, int W,
    float scaling_factor,
    int bias_C,
    int bias_H,
    int bias_W) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate N, C, H, W indices from flattened index
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (C * H * W);

        float val = input[idx];

        // Add bias. Bias is (C, 1, 1), so it's indexed only by channel.
        val = val + bias[c];

        // Clamp (min=0.0, max=1.0)
        val = (val < 0.0f) ? 0.0f : ((val > 1.0f) ? 1.0f : val);

        // Scale
        val = val * scaling_factor;

        // Clamp (min=0.0, max=1.0)
        val = (val < 0.0f) ? 0.0f : ((val > 1.0f) ? 1.0f : val);

        // Divide
        val = val / scaling_factor;

        output[idx] = val;
    }
}

torch::Tensor conv_transpose_bias_add_clamp_scaling_clamp_divide_hip(
    torch::Tensor input,
    torch::Tensor bias,
    float scaling_factor) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    bias = bias.contiguous();

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Get dimensions of the bias tensor
    int bias_C = bias.size(0);
    int bias_H = bias.size(1);
    int bias_W = bias.size(2);

    // Create an empty output tensor on the same device and with the same data type as input
    auto output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_bias_add_clamp_scaling_clamp_divide_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        scaling_factor,
        bias_C, bias_H, bias_W);

    return output;
}
"""

conv_transpose_bias_add_clamp_scaling_clamp_divide = load_inline(
    name="conv_transpose_bias_add_clamp_scaling_clamp_divide",
    cpp_sources=conv_transpose_bias_add_clamp_scaling_clamp_divide_cpp_source,
    functions=["conv_transpose_bias_add_clamp_scaling_clamp_divide_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a transposed convolution, then a fused bias addition, clamping, scaling, clamping, and division using a custom HIP kernel."""
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, bias_shape, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, output_padding=output_padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.scaling_factor = scaling_factor
        # Store a reference to the fused HIP operation
        self.fused_op = conv_transpose_bias_add_clamp_scaling_clamp_divide

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for bias addition, clamping, scaling, clamping, and division
        # The bias tensor (C, 1, 1) is correctly handled by the kernel logic
        # which indexes it only by the channel dimension.
        x = self.fused_op.conv_transpose_bias_add_clamp_scaling_clamp_divide_hip(x, self.bias, self.scaling_factor)
        
        return x