import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for element-wise sum (x = x + x)
elementwise_sum_self_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_sum_self_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = x[idx] + x[idx];
    }
}

torch::Tensor elementwise_sum_self_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_sum_self_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

elementwise_sum_self = load_inline(
    name="elementwise_sum_self",
    cpp_sources=elementwise_sum_self_cpp_source,
    functions=["elementwise_sum_self_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication, group normalization,
    leaky ReLU activation, and an element-wise sum (x = x + x) using custom HIP kernels.
    """
    def __init__(self, input_size, hidden_size, num_groups, eps=1e-5, negative_slope=0.01):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.fc = nn.Linear(input_size, hidden_size).cuda()
        # Initialize GroupNorm and move it to the GPU
        self.gn = nn.GroupNorm(num_groups=num_groups, num_channels=hidden_size, eps=eps).cuda()
        # Initialize LeakyReLU and move it to the GPU
        self.leaky_relu = nn.LeakyReLU(negative_slope=negative_slope).cuda()
        
        # Store the loaded inline extension for element-wise sum (x = x + x)
        self.elementwise_sum_self = elementwise_sum_self

    def forward(self, x):
        """
        Performs the forward pass of the model.

        Args:
            x: Input tensor of shape (batch_size, input_size).

        Returns:
            Output tensor of shape (batch_size, hidden_size).
        """
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication (nn.Linear)
        x = self.fc(x)

        # 2. Group Normalization (nn.GroupNorm)
        x = self.gn(x)

        # 3. Leaky ReLU activation (nn.LeakyReLU)
        x = self.leaky_relu(x)

        # 4. Element-wise sum (x = x + x) using custom HIP kernel
        x = self.elementwise_sum_self.elementwise_sum_self_hip(x)
        
        return x