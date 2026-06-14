import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

max_pooling_3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void max_pooling_3d_kernel(
    const float* in_ptr,
    float* out_ptr,
    long* indices_ptr,
    int N, int C, int D_in, int H_in, int W_in,
    int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding, int dilation, bool return_indices) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int base_offset_in = n_idx * C * D_in * H_in * W_in + c_idx * D_in * H_in * W_in;
        int base_offset_out = n_idx * C * D_out * H_out * W_out + c_idx * D_out * H_out * W_out;

        for (int d_out = threadIdx.x; d_out < D_out; d_out += blockDim.x) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    int current_offset_out = base_offset_out + d_out * H_out * W_out + h_out * W_out + w_out;

                    float max_val = -FLT_MAX;
                    long max_idx = -1;

                    for (int kd = 0; kd < kernel_size; ++kd) {
                        for (int kh = 0; kh < kernel_size; ++kh) {
                            for (int kw = 0; kw < kernel_size; ++kw) {
                                int d_in = d_out * stride - padding + kd * dilation;
                                int h_in = h_out * stride - padding + kh * dilation;
                                int w_in = w_out * stride - padding + kw * dilation;

                                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                    int current_offset_in = base_offset_in + d_in * H_in * W_in + h_in * W_in + w_in;
                                    float val = in_ptr[current_offset_in];

                                    if (val > max_val) {
                                        max_val = val;
                                        max_idx = current_offset_in;
                                    }
                                }
                            }
                        }
                    }

                    out_ptr[current_offset_out] = max_val;
                    if (return_indices) {
                        indices_ptr[current_offset_out] = max_idx;
                    }
                }
            }
        }
    }
}

std::vector<torch::Tensor> max_pooling_3d_hip(
    torch::Tensor input,
    int kernel_size, int stride, int padding, int dilation, bool return_indices) {

    // Ensure input is on CUDA device
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions
    int D_out = (D_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int H_out = (H_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;
    int W_out = (W_in + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    // Create output tensors
    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());
    auto indices = torch::empty({N, C, D_out, H_out, W_out}, input.options().dtype(torch::kLong));

    // Define grid and block dimensions for kernel launch
    const int block_size_x = 256; // Block size for D_out dimension
    const int num_blocks_x = D_out;
    const int num_blocks_y = C;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x);

    // Launch the HIP kernel
    max_pooling_3d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        return_indices ? indices.data_ptr<long>() : nullptr,
        N, C, D_in, H_in, W_in,
        D_out, H_out, W_out,
        kernel_size, stride, padding, dilation, return_indices);

    return {output, indices};
}
"""

max_pooling_3d = load_inline(
    name="max_pooling_3d",
    cpp_sources=max_pooling_3d_cpp_source,
    functions=["max_pooling_3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.ceil_mode = ceil_mode
        self.max_pooling_3d = max_pooling_3d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel
        results = self.max_pooling_3d.max_pooling_3d_hip(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.return_indices
        )
        
        # If return_indices is False, the second tensor in results will be empty and unused
        return results[0]