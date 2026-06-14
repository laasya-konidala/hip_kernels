import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_mish_tanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, tanhf

// Fused kernel for Mish and Tanh activations
__global__ void fused_mish_tanh_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // Mish activation: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x))
        float softplus_val = logf(1.0f + expf(val));
        float mish_val = val * tanhf(softplus_val);
        
        // Tanh activation on the result of Mish
        output[idx] = tanhf(mish_val);
    }
}

torch::Tensor fused_mish_tanh_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    fused_mish_tanh_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);

    return output;
}
"""

fused_mish_tanh = load_inline(
    name="fused_mish_tanh",
    cpp_sources=conv3d_mish_tanh_cpp_source,
    functions=["fused_mish_tanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0) -> None:
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.fused_mish_tanh = fused_mish_tanh

    def forward(self, x):
        x = self.conv(x)
        return self.fused_mish_tanh.fused_mish_tanh_hip(x)