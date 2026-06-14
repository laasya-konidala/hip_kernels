import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

min_reduction_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void min_reduction_kernel(const float* x, float* out, int N, int M, int reduce_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float current_min = FLT_MAX; // Initialize with a large value
        int stride = M;

        if (reduce_dim == 0) {
            // Reduce over the first dimension (N)
            // Access elements: x[idx * M + i]
            for (int i = 0; i < M; ++i) {
                float val = x[idx * stride + i];
                if (val < current_min) {
                    current_min = val;
                }
            }
        } else if (reduce_dim == 1) {
            // Reduce over the second dimension (M)
            // Access elements: x[i * N + idx]
            for (int i = 0; i < N; ++i) {
                float val = x[i * stride + idx];
                if (val < current_min) {
                    current_min = val;
                }
            }
        }
        
        out[idx] = current_min;
    }
}

torch::Tensor min_reduction_hip(torch::Tensor x, int dim) {
    // Ensure the input tensor is on the CUDA device
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get dimensions of the input tensor
    int N = x.size(0);
    int M = x.size(1);

    // Create an output tensor with the reduced dimension removed
    // The size of the output tensor will be (N, M)[dim]
    auto out = torch::zeros_like(x.select(dim, 0));

    const int block_size = 256;
    const int num_blocks = (out.numel() + block_size - 1) / block_size;

    // Launch the HIP kernel
    min_reduction_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        N,
        M,
        dim
    );

    return out;
}
"""

min_reduction = load_inline(
    name="min_reduction",
    cpp_sources=min_reduction_cpp_source,
    functions=["min_reduction_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs min reduction over a specific dimension using a custom HIP kernel."""
    def __init__(self, dim: int):
        """
        Initializes the model with the dimension to reduce over.

        Args:
            dim (int): The dimension to reduce over.
        """
        super(ModelNew, self).__init__()
        self.dim = dim
        self.min_reduction = min_reduction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies min reduction over the specified dimension to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after min reduction over the specified dimension.
        """
        return self.min_reduction.min_reduction_hip(x, self.dim)

batch_size = 128
dim1 = 4096
dim2 = 4095

def get_inputs():
    x = torch.rand(batch_size, dim1, dim2)
    return [x]

def get_init_inputs():
    return [1] # Example, change to desired dimension