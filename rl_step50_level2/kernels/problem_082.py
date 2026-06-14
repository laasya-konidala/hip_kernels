import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_tanh_scaling_biasadd_max_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void conv_tanh_scaling_biasadd_max_kernel(
    const float* conv_out_ptr,
    const float* scaling_factor_ptr,
    const float* bias_ptr,
    float* out_ptr,
    int N, int C, int H, int W) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate N, C, H, W indices from flattened index
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (W * H * C);

        // Calculate linear index for 4D tensor (N, C, H, W)
        auto linear_idx = n * (C * H * W) + c * (H * W) + h * W + w;

        // 1. Tanh activation
        float val = tanhf(conv_out_ptr[linear_idx]);

        // 2. Scaling
        // Assuming scaling_factor is a scalar
        val = val * scaling_factor_ptr[0];

        // 3. Bias addition
        // Bias is (C, 1, 1), so it's indexed only by channel
        val = val + bias_ptr[c];
        
        // 4. Max-pooling is not directly implemented in this kernel.
        // The output of this kernel will be fed into PyTorch's MaxPool2d.
        out_ptr[linear_idx] = val;
    }
}

torch::Tensor conv_tanh_scaling_biasadd_max_hip(
    torch::Tensor conv_out,
    float scaling_factor,
    torch::Tensor bias) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    bias = bias.contiguous();

    // Get dimensions of the input tensor from conv_out
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int H = conv_out.size(2);
    int W = conv_out.size(3);

    // Create an output tensor with the same shape and type as the input
    auto out = torch::zeros_like(conv_out);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int total_elements = N * C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_tanh_scaling_biasadd_max_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // Pointer to conv output data
        &scaling_factor,                // Pointer to scaling factor (scalar)
        bias.data_ptr<float>(),         // Pointer to bias data (indexed by channel)
        out.data_ptr<float>(),          // Pointer to output data
        N, C, H, W                      // Dimensions passed to the kernel
    );

    return out;
}
"""

conv_tanh_scaling_biasadd_max = load_inline(
    name="conv_tanh_scaling_biasadd_max",
    cpp_sources=conv_tanh_scaling_biasadd_max_cpp_source,
    functions=["conv_tanh_scaling_biasadd_max_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor, bias_shape, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.scaling_factor = scaling_factor
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.max_pool = nn.MaxPool2d(pool_kernel_size).cuda()
        self.conv_tanh_scaling_biasadd_max = conv_tanh_scaling_biasadd_max

    def forward(self, x):
        # Ensure the input tensor is on the GPU
        if not x.is_cuda:
            x = x.cuda()

        # Convolution
        x = self.conv(x)
        
        # Call the fused HIP kernel for tanh, scaling, bias addition
        # The scaling_factor is a scalar, and bias is (C, 1, 1)
        x = self.conv_tanh_scaling_biasadd_max.conv_tanh_scaling_biasadd_max_hip(x, self.scaling_factor, self.bias)
        
        # Max-pooling (PyTorch's optimized implementation)
        x = self.max_pool(x)
        
        return x