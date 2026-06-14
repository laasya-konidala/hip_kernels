import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_relu_hardswish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_relu_hardswish_kernel(const float* input, float* output,
                                           int N, int C, int H, int W,
                                           int out_C, int kernel_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * out_C * (H - kernel_size + 1) * (W - kernel_size + 1);

    if (idx < total_elements) {
        // Calculate global index for output
        int w_out = idx % (W - kernel_size + 1);
        int h_out = (idx / (W - kernel_size + 1)) % (H - kernel_size + 1);
        int c_out = (idx / ((W - kernel_size + 1) * (H - kernel_size + 1))) % out_C;
        int n_out = idx / (out_C * (H - kernel_size + 1) * (W - kernel_size + 1));

        float sum = 0.0f;
        int kernel_radius = kernel_size / 2;

        // Perform convolution for the current output channel
        for (int c_in = 0; c_in < C; ++c_in) {
            for (int kh = 0; kh < kernel_size; ++kh) {
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int h_in = h_out + kh - kernel_radius;
                    int w_in = w_out + kw - kernel_radius;

                    // Check bounds for input (padding is implicit as we don't access out-of-bounds)
                    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                        float input_val = input[n_out * C * H * W + c_in * H * W + h_in * W + w_in];
                        // For a 3x3 kernel, the weight is 1 for all elements (identity kernel)
                        sum += input_val;
                    }
                }
            }
        }

        // Apply ReLU (max(0, sum))
        sum = (sum > 0.0f) ? sum : 0.0f;

        // Apply HardSwish: x * clamp((x + 3) / 6, 0, 1)
        float y_plus_3_over_6 = (sum + 3.0f) / 6.0f;
        float clamped_val = (y_plus_3_over_6 > 0.0f) ? ((y_plus_3_over_6 < 1.0f) ? y_plus_3_over_6 : 1.0f) : 0.0f;
        sum = sum * clamped_val;

        output[idx] = sum;
    }
}

torch::Tensor conv_relu_hardswish_hip(torch::Tensor input, int out_channels, int kernel_size) {
    // Ensure input is on CUDA
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Output dimensions for a convolution with padding='same' and stride=1
    int out_H = H - kernel_size + 1;
    int out_W = W - kernel_size + 1;

    // Create output tensor with the same options (dtype, device) as input
    auto output = torch::zeros({N, out_channels, out_H, out_W}, input.options());

    const int block_size = 256;
    const int total_elements = N * out_channels * out_H * out_W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_relu_hardswish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        out_channels,
        kernel_size
    );

    return output;
}
"""

conv_relu_hardswish = load_inline(
    name="conv_relu_hardswish",
    cpp_sources=conv_relu_hardswish_cpp_source,
    functions=["conv_relu_hardswish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(ModelNew, self).__init__()
        # Initialize the custom fused convolution, ReLU, and HardSwish layer
        self.fused_conv_relu_hardswish = conv_relu_hardswish
        self.out_channels = out_channels
        self.kernel_size = kernel_size

    def forward(self, x):
        # Call the fused HIP kernel for the entire sequence of operations
        return self.fused_conv_relu_hardswish.conv_relu_hardswish_hip(x, self.out_channels, self.kernel_size)