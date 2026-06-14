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
    const float* in_ptr,
    float* out_ptr,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int base_idx_in = n_idx * C * H_in * W_in + c_idx * H_in * W_in;

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                int current_max_val = INT_MIN; // Initialize with a very small value
                int h_start = h_out * stride - padding;
                int w_start = w_out * stride - padding;

                for (int kh = 0; kh < kernel_size; ++kh) {
                    for (int kw = 0; kw < kernel_size; ++kw) {
                        int h_in = h_start + kh * dilation;
                        int w_in = w_start + kw * dilation;

                        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            int current_idx_in = base_idx_in + h_in * W_in + w_in;
                            current_max_val = fmaxf(current_max_val, in_ptr[current_idx_in]);
                        }
                    }
                }

                int current_idx_out = n_idx * C * H_out * W_out + c_idx * H_out * W_out + h_out * W_out + w_out;
                out_ptr[current_idx_out] = current_max_val;
            }
        }
    }
}

torch::Tensor max_pooling_2d_hip(
    torch::Tensor input,
    int kernel_size, int stride, int padding, int dilation) {

    // Ensure input is on CUDA device
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output dimensions based on PyTorch's MaxPool2d formula
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Create output tensor
    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    // Kernel launch parameters
    dim3 block_dim(1, 1); // Each thread processes one (N, C) pair
    dim3 grid_dim(N, C);

    max_pooling_2d_kernel<<<grid_dim, block_dim>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding, dilation);

    return output;
}
"""

max_pooling_2d = load_inline(
    name="max_pooling_2d",
    cpp_sources=max_pooling_2d_cpp_source,
    functions=["max_pooling_2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int, padding: int, dilation: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.max_pooling_2d = max_pooling_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_pooling_2d.max_pooling_2d_hip(x, self.kernel_size, self.stride, self.padding, self.dilation)