import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

avg_pool_2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void avg_pool_2d_kernel(
    const float* x_ptr,
    float* out_ptr,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size, int stride, int padding) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N * C * H_out * W_out;

    if (idx < total_elements_out) {
        // Decompose idx into N, C, H_out, W_out
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / (W_out * H_out)) % C;
        int n = idx / (W_out * H_out * C);

        float sum = 0.0f;
        int pool_size = kernel_size; // For AvgPool2d, kernel_size is the same for both dimensions
        int pool_elements = pool_size * pool_size;

        // Calculate input window start
        int h_start = h_out * stride - padding;
        int w_start = w_out * stride - padding;

        // Iterate over the kernel window
        for (int kh = 0; kh < pool_size; ++kh) {
            for (int kw = 0; kw < pool_size; ++kw) {
                int h_in = h_start + kh;
                int w_in = w_start + kw;

                // Check bounds for input
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    // Calculate linear index for input (NCHW format)
                    int input_idx = n * (C * H_in * W_in) + c * (H_in * W_in) + h_in * W_in + w_in;
                    sum += x_ptr[input_idx];
                }
            }
        }
        // Calculate linear index for output (NCHW format)
        int output_idx = n * (C * H_out * W_out) + c * (H_out * W_out) + h_out * W_out + w_out;
        out_ptr[output_idx] = sum / pool_elements;
    }
}

torch::Tensor avg_pool_2d_hip(
    torch::Tensor x,
    int kernel_size,
    int stride,
    int padding) {

    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get input dimensions
    int N = x.size(0);
    int C = x.size(1);
    int H_in = x.size(2);
    int W_in = x.size(3);

    // Calculate output dimensions based on PyTorch's AvgPool2d formula
    // L_out = floor((L_in + 2*padding - dilation*(kernel_size-1) - 1)/stride) + 1
    // For AvgPool2d, dilation is always 1.
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    // Create output tensor with the same options (dtype, device) as input
    auto out = torch::zeros({N, C, H_out, W_out}, x.options());

    // Get raw pointers to tensor data
    const float* x_data_ptr = x.data_ptr<float>();
    float* out_data_ptr = out.data_ptr<float>();

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    int total_elements_out = N * C * H_out * W_out;
    int num_blocks = (total_elements_out + block_size - 1) / block_size;

    // Launch the HIP kernel
    avg_pool_2d_kernel<<<num_blocks, block_size>>>(
        x_data_ptr,
        out_data_ptr,
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding);

    return out;
}
"""

avg_pool_2d = load_inline(
    name="avg_pool_2d",
    cpp_sources=avg_pool_2d_cpp_source,
    functions=["avg_pool_2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.avg_pool_2d = avg_pool_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.avg_pool_2d.avg_pool_2d_hip(x, self.kernel_size, self.stride, self.padding)