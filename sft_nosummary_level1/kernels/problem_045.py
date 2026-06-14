import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

avg_pool_2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For floorf

__global__ void avg_pool_2d_kernel(
    const float* input,
    float* output,
    int N, int C, int H_in, int W_in,
    int H_out, int W_out,
    int kernel_size, int stride, int padding) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                int count = 0;

                int h_start = h_out * stride - padding;
                int w_start = w_out * stride - padding;

                for (int kh = 0; kh < kernel_size; ++kh) {
                    for (int kw = 0; kw < kernel_size; ++kw) {
                        int h_in = h_start + kh;
                        int w_in = w_start + kw;

                        if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                            int input_idx = n_idx * C * H_in * W_in +
                                            c_idx * H_in * W_in +
                                            h_in * W_in + w_in;
                            sum += input[input_idx];
                            count++;
                        }
                    }
                }

                int output_idx = n_idx * C * H_out * W_out +
                                 c_idx * H_out * W_out +
                                 h_out * W_out + w_out;
                output[output_idx] = sum / count;
            }
        }
    }
}

torch::Tensor avg_pool_2d_hip(
    torch::Tensor input,
    int kernel_size, int stride, int padding) {

    auto N = input.size(0);
    auto C = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    if (stride == 0) {
        stride = kernel_size;
    }

    auto H_out = std::floor((H_in + 2 * padding - kernel_size) / static_cast<float>(stride)) + 1;
    auto W_out = std::floor((W_in + 2 * padding - kernel_size) / static_cast<float>(stride)) + 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    const int block_size_x = 16;
    const int block_size_y = 16;
    const dim3 blocks(H_out, W_out);
    const dim3 threads(block_size_x, block_size_y);

    avg_pool_2d_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out,
        kernel_size, stride, padding);

    return output;
}
"""

avg_pool_2d = load_inline(
    name="avg_pool_2d",
    cpp_sources=avg_pool_2d_cpp_source,
    functions=["avg_pool_2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.avg_pool_2d = avg_pool_2d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.avg_pool_2d.avg_pool_2d_hip(x, self.kernel_size, self.stride, self.padding)