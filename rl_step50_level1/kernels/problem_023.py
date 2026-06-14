import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf

__global__ void softmax_kernel(const float* x, float* out, int batch_size, int num_features) {
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        // Calculate the starting index for the current batch item
        int start_idx = batch_idx * num_features;

        // Find the maximum value for the current batch item (for numerical stability)
        float max_val = x[start_idx];
        for (int j = 1; j < num_features; ++j) {
            max_val = fmaxf(max_val, x[start_idx + j]);
        }

        // Compute the sum of exponentials (denominator for softmax)
        float sum_exp = 0.0f;
        for (int j = 0; j < num_features; ++j) {
            sum_exp += expf(x[start_idx + j] - max_val);
        }

        // Compute softmax and store the result
        for (int j = 0; j < num_features; ++j) {
            out[start_idx + j] = expf(x[start_idx + j] - max_val) / sum_exp;
        }
    }
}

torch::Tensor softmax_hip(torch::Tensor x) {
    // Ensure input is on CUDA and is of float32 type
    if (!x.is_cuda()) {
        x = x.cuda();
    }
    if (x.dtype() != torch::kFloat) {
        x = x.to(torch::kFloat);
    }

    // Get dimensions
    int batch_size = x.size(0);
    int num_features = x.size(1);

    // Create output tensor with the same shape and type as input
    auto out = torch::zeros_like(x);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = batch_size; // Each block processes one batch item

    // Launch the HIP kernel
    softmax_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),     // Input data pointer
        out.data_ptr<float>(),    // Output data pointer
        batch_size,              // Batch size
        num_features             // Number of features
    );

    return out;
}
"""

softmax_hip_extension = load_inline(
    name="softmax_hip_extension",
    cpp_sources=softmax_cpp_source,
    functions=["softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a Softmax activation using a custom HIP kernel.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.softmax_hip_func = softmax_hip_extension.softmax_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies Softmax activation to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, num_features).

        Returns:
            torch.Tensor: Output tensor with Softmax applied, same shape as input.
        """
        return self.softmax_hip_func(x)

batch_size = 4096
dim = 393216

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []