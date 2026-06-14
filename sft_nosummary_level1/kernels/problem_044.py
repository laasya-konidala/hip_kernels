import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

avg_pool_1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For floorf

__global__ void avg_pool_1d_kernel(const float* input, float* output,
                                   int N, int C, int L_in, int L_out,
                                   int kernel_size, int stride, int padding) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int base_input_idx = n_idx * C * L_in + c_idx * L_in;

        for (int l_out_idx = threadIdx.x; l_out_idx < L_out; l_out_idx += blockDim.x) {
            int start = l_out_idx * stride - padding;
            int end = start + kernel_size;

            float sum = 0.0f;
            int count = 0;

            for (int k = start; k < end; ++k) {
                if (k >= 0 && k < L_in) {
                    sum += input[base_input_idx + k];
                    ++count;
                }
            }

            output[n_idx * C * L_out + c_idx * L_out + l_out_idx] = count > 0 ? sum / count : 0.0f;
        }
    }
}

torch::Tensor avg_pool_1d_hip(torch::Tensor input, int kernel_size, int stride, int padding) {
    // Ensure input is on CUDA device
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get input dimensions
    int N = input.size(0);
    int C = input.size(1);
    int L_in = input.size(2);

    // Calculate output length using PyTorch's formula for nn.AvgPool1d
    int L_out = std::floor((L_in + 2 * padding - kernel_size) / static_cast<float>(stride)) + 1;

    // Create output tensor
    auto output = torch::empty({N, C, L_out}, input.options());

    // Define kernel launch parameters
    const int block_size = 256; // A common block size, adjust for optimal performance
    dim3 grid_dim(std::min(N, 65535), std::min(C, 65535)); // Limit dimensions to 65535 for compatibility

    // Launch the kernel
    avg_pool_1d_kernel<<<grid_dim, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, L_in, L_out,
        kernel_size, stride, padding
    );

    return output;
}
"""

avg_pool_1d = load_inline(
    name="avg_pool_1d",
    cpp_sources=avg_pool_1d_cpp_source,
    functions=["avg_pool_1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.avg_pool_1d = avg_pool_1d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.avg_pool_1d.avg_pool_1d_hip(x, self.kernel_size, self.stride, self.padding)