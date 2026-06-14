import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

max_pooling_2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void max_pooling_2d_kernel(
    const float* x_ptr,
    float* out_ptr,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C * H_out * W_out;

    if (idx < total_elements_out) {
        // Decompose idx into N, C, H_out, W_out
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / (W_out * H_out)) % C;
        int n = idx / (W_out * H_out * C);

        float max_val = -FLT_MAX; // Initialize with a very small float value

        // Calculate input window start
        int h_start = h_out * stride - padding;
        int w_start = w_out * stride - padding;

        for (int kh = 0; kh < kernel_size; ++kh) {
            for (int kw = 0; kw < kernel_size; ++kw) {
                int h_in = h_start + kh * dilation;
                int w_in = w_start + kw * dilation;

                // Check bounds for input
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    // Calculate linear index for input (NCHW format)
                    int in_idx = n * (C * H_in * W_in) + c * (H_in * W_in) + h_in * W_in + w_in;
                    float val = x_ptr[in_idx];
                    if (val > max_val) {
                        max_val = val;
                    }
                }
            }
        }
        // Calculate linear index for output (NCHW format)
        int out_idx = n * (C * H_out * W_out) + c * (H_out * W_out) + h_out * W_out + w_out;
        out_ptr[out_idx] = max_val;
    }
}

torch::Tensor max_pooling_2d_hip(
    torch::Tensor x,
    int kernel_size, int stride, int padding, int dilation) {

    // Ensure input is on CUDA
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get input dimensions
    int N = x.size(0);
    int C = x.size(1);
    int H_in = x.size(2);
    int W_in = x.size(3);

    // Calculate output dimensions based on PyTorch's MaxPool2d formula
    // L_out = floor((L_in + 2*padding - dilation*(kernel_size-1) - 1)/stride) + 1
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Create output tensor with the same options (dtype, device) as input
    auto out = torch::zeros({N, C, H_out, W_out}, x.options());

    const int block_size = 256;
    const int total_elements_out = N * C * H_out * W_out;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    max_pooling_2d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding, dilation);

    return out;
}
"""

max_pooling_2d = load_inline(
    name="max_pooling_2d",
    cpp_sources=max_pooling_2d_cpp_source,
    functions=["max_pooling_2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.max_pooling_2d = max_pooling_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_pooling_2d.max_pooling_2d_hip(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation
        )