import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_asymmetric_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv2d_asymmetric_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int K_h, int K_w,
    int S_h, int S_w,
    int P_h, int P_w,
    int D_h, int D_w,
    int G) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out
        int w_out = idx % ((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w);
        int h_out = (idx / ((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w)) % ((H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h);
        int c_out = (idx / ((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h) ) % C_out;
        int n = idx / (C_out * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w);

        // Calculate input window start
        int h_start = h_out * S_h - P_h;
        int w_start = w_out * S_w - P_w;

        // Output value for current thread
        float out_val = 0.0f;

        // Loop over input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Loop over kernel elements
            for (int k_h = 0; k_h < K_h; ++k_h) {
                for (int k_w = 0; k_w < K_w; ++k_w) {
                    // Calculate input spatial coordinates
                    int h_in = h_start + k_h * D_h;
                    int w_in = w_start + k_w * D_w;

                    // Check bounds for input
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        // Calculate flattened indices
                        int input_idx = n * (C_in * H_in * W_in) + c_in * (H_in * W_in) + h_in * W_in + w_in;
                        int weight_idx = c_out * (C_in * K_h * K_w) + c_in * (K_h * K_w) + k_h * K_w + k_w;

                        // Accumulate
                        out_val += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }

        // Store result
        int output_idx = n * (C_out * (H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w) +
                         c_out * ((H_in + 2 * P_h - D_h * (K_h - 1) - 1) / S_h * (W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w) +
                         h_out * ((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / S_w) + w_out;
        output[output_idx] = out_val;
    }
}

torch::Tensor conv2d_asymmetric_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_h, int stride_w,
    int padding_h, int padding_w,
    int dilation_h, int dilation_w,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Calculate output dimensions
    int H_out = (H_in + 2 * padding_h - dilation_h * (K_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (K_w - 1) - 1) / stride_w + 1;

    // Create output tensor
    torch::Tensor output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv2d_asymmetric_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K_h, K_w,
        stride_h, stride_w,
        padding_h, padding_w,
        dilation_h, dilation_w,
        groups);

    return output;
}
"""

conv2d_asymmetric = load_inline(
    name="conv2d_asymmetric",
    cpp_sources=conv2d_asymmetric_cpp_source,
    functions=["conv2d_asymmetric_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1), padding: tuple = (0, 0), dilation: tuple = (1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize weight tensor and move to GPU
        self.weight = torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1]).cuda()
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.conv2d_asymmetric = conv2d_asymmetric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()
        return self.conv2d_asymmetric.conv2d_asymmetric_hip(
            x,
            self.weight,
            self.stride[0], self.stride[1],
            self.padding[0], self.padding[1],
            self.dilation[0], self.dilation[1],
            self.groups
        )