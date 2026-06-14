import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_clamp_divide_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void conv_transpose_clamp_divide_kernel(const float* input, float* output, int size, float min_value, float divisor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // Clamp operation
        if (val < min_value) {
            val = min_value;
        }
        
        // Division operation
        val = val / divisor;
        
        output[idx] = val;
    }
}

torch::Tensor conv_transpose_clamp_divide_hip(torch::Tensor input, float min_value, float divisor) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    conv_transpose_clamp_divide_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        min_value,
        divisor
    );

    return output;
}
"""

conv_transpose_clamp_divide = load_inline(
    name="conv_transpose_clamp_divide",
    cpp_sources=conv_transpose_clamp_divide_cpp_source,
    functions=["conv_transpose_clamp_divide_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, min_value, divisor) -> None:
        super().__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.min_value = min_value
        self.divisor = divisor
        self.conv_transpose_clamp_divide = conv_transpose_clamp_divide

    def forward(self, x):
        x = self.conv_transpose(x)
        return self.conv_transpose_clamp_divide.conv_transpose_clamp_divide_hip(x, self.min_value, self.divisor)