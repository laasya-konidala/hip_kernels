import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

avg_pool1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void avg_pool1d_kernel(const float* x_ptr, float* out_ptr,
                                   int N, int C, int L_in, int L_out,
                                   int kernel_size, int stride, int padding) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_out_elements = N * C * L_out;

    if (idx < total_out_elements) {
        // Decompose idx into (n, c, l_out)
        int n = idx / (C * L_out);
        int c = (idx / L_out) % C;
        int l_out = idx % L_out;

        // Calculate the starting index for the current window in the input tensor
        int l_start = l_out * stride - padding;

        // Calculate the sum of elements in the current window
        float window_sum = 0.0f;
        int valid_elements_in_window = 0;

        for (int i = 0; i < kernel_size; ++i) {
            int current_l_in = l_start + i;
            // Check if the current index is within the bounds of the input tensor
            if (current_l_in >= 0 && current_l_in < L_in) {
                // Calculate the flattened index for the input tensor
                int input_idx = n * C * L_in + c * L_in + current_l_in;
                window_sum += x_ptr[input_idx];
                valid_elements_in_window++;
            }
        }

        // Calculate the average for the current window
        // If valid_elements_in_window is 0, the result will be 0.0f (as per PyTorch's AvgPool1d behavior)
        float average = valid_elements_in_window > 0 ? window_sum / valid_elements_in_window : 0.0f;

        // Calculate the flattened index for the output tensor
        int output_idx = n * C * L_out + c * L_out + l_out;
        out_ptr[output_idx] = average;
    }
}

torch::Tensor avg_pool1d_hip(torch::Tensor x, int kernel_size, int stride, int padding) {
    // Ensure the input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on CUDA device.");
    x = x.contiguous();

    // Get dimensions of the input tensor
    int N = x.size(0); // batch_size
    int C = x.size(1); // in_channels
    int L_in = x.size(2); // input_length

    // Calculate output length based on PyTorch's AvgPool1d formula:
    // output_length = floor((input_length + 2 * padding - kernel_size) / stride) + 1
    int L_out = (L_in + 2 * padding - kernel_size) / stride + 1;

    // Create an empty output tensor on the CUDA device with the calculated shape and data type
    auto out = torch::empty({N, C, L_out}, x.options());

    // Get raw pointers to the tensor data
    const float* x_data_ptr = x.data_ptr<float>();
    float* out_data_ptr = out.data_ptr<float>();

    // Calculate the total number of output elements
    int total_out_elements = N * C * L_out;

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (total_out_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    avg_pool1d_kernel<<<num_blocks, block_size>>>(
        x_data_ptr, out_data_ptr,
        N, C, L_in, L_out,
        kernel_size, stride, padding
    );

    return out;
}
"""

avg_pool1d = load_inline(
    name="avg_pool1d",
    cpp_sources=avg_pool1d_cpp_source,
    functions=["avg_pool1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.avg_pool1d = avg_pool1d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.avg_pool1d.avg_pool1d_hip(x, self.kernel_size, self.stride, self.padding)