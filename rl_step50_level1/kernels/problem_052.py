import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyPyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

argmin_dim1_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX
#include <cmath>   // For fminf

__global__ void argmin_dim1_kernel(const float* x, int* out, int B, int D1, int D2) {
    // Each block processes one (B, D2) element of the output.
    // `blockIdx.x` corresponds to `d2_idx`.
    int d2_idx = blockIdx.x;

    // Initialize the minimum value and its index for this block.
    // We start with the maximum possible float value and an invalid index.
    float min_val = FLT_MAX;
    int min_idx_d1 = -1;

    // Each thread in the block will process multiple elements along dimension 1.
    for (int d1_idx = threadIdx.x; d1_idx < D1; d1_idx += blockDim.x) {
        // Calculate the flattened index for the current element.
        // The element is x[b_idx][d1_idx][d2_idx].
        // Since `d2_idx` is fixed for this block, we only need to vary `b_idx` and `d1_idx`.
        // The flattened index for x[b][d1][d2] is b * (D1 * D2) + d1 * D2 + d2.
        // Here, `d2` is `d2_idx` and `b` ranges from 0 to B-1.
        for (int b_idx = 0; b_idx < B; ++b_idx) {
            float val = x[b_idx * D1 * D2 + d1_idx * D2 + d2_idx];
            if (val < min_val) {
                min_val = val;
                min_idx_d1 = d1_idx;
            }
        }
    }

    // Store the final result for this (B, D2) element.
    // The output tensor `out` has shape (B, D2).
    // The index for out[b][d2] is b * D2 + d2.
    // Since `d2_idx` is `blockIdx.x`, we need to iterate `b_idx` from 0 to B-1.
    for (int b_idx = 0; b_idx < B; ++b_idx) {
        out[b_idx * D2 + d2_idx] = min_idx_d1;
    }
}

torch::Tensor argmin_dim1_hip(torch::Tensor x) {
    // Input validation
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(x.dim() == 3, "Input tensor must be 3-dimensional (B, D1, D2)");

    // Get dimensions of the input tensor
    int B = x.size(0);
    int D1 = x.size(1);
    int D2 = x.size(2);

    // Create an output tensor of shape (B, D2) to store the argmin indices along dimension 1.
    // The data type for argmin output is typically int32.
    auto out = torch::zeros({B, D2}, x.options().dtype(torch::kInt));

    // Each block processes one element along dimension 2 (D2).
    // So, the number of blocks needed is equal to D2.
    int num_blocks = D2;
    const int block_size = 256; // A common block size for GPUs

    // Launch the HIP kernel
    // Each block will have `block_size` threads.
    // `num_blocks` blocks will be launched, each processing one `d2_idx`.
    argmin_dim1_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),     // Pointer to input data
        out.data_ptr<int>(),      // Pointer to output data
        B,                       // Batch size
        D1,                      // Dimension 1 size
        D2                       // Dimension 2 size
    );

    return out;
}
"""

argmin_dim1 = load_inline(
    name="argmin_dim1",
    cpp_sources=argmin_dim1_cpp_source,
    functions=["argmin_dim1_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim
        if dim == 1:
            self.argmin_dim1 = argmin_dim1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.dim == 1:
            return self.argmin_dim1.argmin_dim1_hip(x)
        else:
            # For other dimensions, fall back to PyTorch's implementation
            return torch.argmin(x, dim=self.dim)

batch_size = 128
dim1 = 4096
dim2 = 4095
dim = 1

def get_inputs():
    x = torch.rand(batch_size, dim1, dim2).cuda() # Ensure input is on GPU
    return [x]

def get_init_inputs():
    return [dim]