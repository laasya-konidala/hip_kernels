import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, sqrtf, powf

__global__ void gelu_kernel(const float* x, float* out, int size) {
    const float k_gelu = 0.044715f; // Constant for the approximation
    const float sqrt_2_over_pi = 0.7978845608f; // sqrt(2/pi)

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        
        // Calculate the GELU approximation
        // 0.5 * x * (1.0 + tanhf(sqrt(2.0 / pi) * (x + 0.044715 * x^3)))
        float inner_term = sqrt_2_over_pi * (val + k_gelu * powf(val, 3.0f));
        float tanh_result = tanhf(inner_term);
        out[idx] = 0.5f * val * (1.0f + tanh_result);
    }
}

torch::Tensor gelu_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

gelu = load_inline(
    name="gelu",
    cpp_sources=gelu_cpp_source,
    functions=["gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT).
    Reference: Gaussian Error Linear Units (GELU) paper: https://arxiv.org/abs/1606.08415
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.gelu = gelu

    def forward(self, x):
        return self.gelu.gelu_hip(x)