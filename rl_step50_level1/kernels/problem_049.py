import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

max_reduction_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void max_reduction_kernel(const float* x, float* out, int N, int M, int reduce_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        float max_val = -FLT_MAX; // Initialize with a very small float value
        int stride = M;

        // Calculate the starting index for the current reduction slice
        int start_idx = idx * stride;

        // Iterate over the elements in the current reduction slice
        for (int j = 0; j < stride; ++j) {
            float val = x[start_idx + j];
            if (val > max_val) {
                max_val = val;
            }
        }
        out[idx] = max_val;
    }
}

torch::Tensor max_reduction_hip(torch::Tensor x, int dim) {
    // Ensure the input tensor is on the CUDA device
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get the dimensions of the input tensor
    auto N = x.size(0); // batch_size
    auto M = x.size(1); // dim1

    // Determine the dimension to reduce over (0 for batch_size, 1 for dim1)
    int reduce_dim = dim;

    // Create an output tensor with the reduced dimension removed
    // If reducing over dim 0, the output shape is (M)
    // If reducing over dim 1, the output shape is (N)
    auto out = (reduce_dim == 0) ? torch::zeros(M, x.options()) : torch::zeros(N, x.options());

    const int block_size = 256;
    const int num_blocks = (reduce_dim == 0) ? M : N;

    // Launch the HIP kernel
    max_reduction_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        N,
        M,
        reduce_dim
    );

    return out;
}
"""

max_reduction = load_inline(
    name="max_reduction",
    cpp_sources=max_reduction_cpp_source,
    functions=["max_reduction_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.max_reduction = max_reduction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_reduction.max_reduction_hip(x, self.dim)

batch_size = 128
dim1 = 4096
dim2 = 4095

def get_inputs():
    x = torch.rand(batch_size, dim1, dim2)
    return [x]

def get_init_inputs():
    return [1] # Example, change to desired dimension