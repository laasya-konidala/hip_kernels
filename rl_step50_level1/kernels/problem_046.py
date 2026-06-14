import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

avg_pool3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void avg_pool3d_kernel(
    const float* in_ptr,
    float* out_ptr,
    int N, int C, int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_out_elements = N * C * D_out * H_out * W_out;

    if (idx < total_out_elements) {
        // Decompose idx into N, C, D_out, H_out, W_out coordinates
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int d_out = (idx / (W_out * H_out)) % D_out;
        int c = (idx / (W_out * H_out * D_out)) % C;
        int n = idx / (W_out * H_out * D_out * C);

        float sum = 0.0f;
        int pool_volume = kernel_size * kernel_size * kernel_size;
        int pool_elements_counted = 0;

        // Calculate input window start
        int d_start = d_out * stride - padding;
        int h_start = h_out * stride - padding;
        int w_start = w_out * stride - padding;

        // Iterate over the kernel window
        for (int kd = 0; kd < kernel_size; ++kd) {
            for (int kh = 0; kh < kernel_size; ++kh) {
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int current_d = d_start + kd;
                    int current_h = h_start + kh;
                    int current_w = w_start + kw;

                    // Check bounds for input
                    if (current_d >= 0 && current_d < D_in &&
                        current_h >= 0 && current_h < H_in &&
                        current_w >= 0 && current_w < W_in) {
                        
                        // Calculate linear index for input (NCDHW format)
                        int in_idx = n * (C * D_in * H_in * W_in) +
                                     c * (D_in * H_in * W_in) +
                                     current_d * (H_in * W_in) +
                                     current_h * W_in +
                                     current_w;
                        sum += in_ptr[in_idx];
                        pool_elements_counted++;
                    }
                }
            }
        }
        // Calculate average, handling edge cases where padding might lead to fewer elements
        float avg_val = (pool_elements_counted > 0) ? sum / pool_elements_counted : 0.0f;

        // Calculate linear index for output (NCDHW format)
        int out_idx = n * (C * D_out * H_out * W_out) +
                      c * (D_out * H_out * W_out) +
                      d_out * (H_out * W_out) +
                      h_out * W_out +
                      w_out;
        out_ptr[out_idx] = avg_val;
    }
}

torch::Tensor avg_pool3d_hip(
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
    int D_in = x.size(2);
    int H_in = x.size(3);
    int W_in = x.size(4);

    // Calculate output dimensions based on PyTorch's AvgPool3d formula
    // L_out = floor((L_in + 2*padding - kernel_size) / stride) + 1
    int D_out = (D_in + 2 * padding - kernel_size) / stride + 1;
    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    // Create output tensor with the same options (dtype, device) as input
    auto out = torch::zeros({N, C, D_out, H_out, W_out}, x.options());

    const int block_size = 256;
    const int total_out_elements = N * C * D_out * H_out * W_out;
    const int num_blocks = (total_out_elements + block_size - 1) / block_size;

    avg_pool3d_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, stride, padding);

    return out;
}
"""

avg_pool3d = load_inline(
    name="avg_pool3d",
    cpp_sources=avg_pool3d_cpp_source,
    functions=["avg_pool3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs 3D Average Pooling using a custom HIP kernel."""
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        # If stride is None, it defaults to kernel_size as per PyTorch AvgPool3d behavior
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.avg_pool3d = avg_pool3d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.avg_pool3d.avg_pool3d_hip(x, self.kernel_size, self.stride, self.padding)