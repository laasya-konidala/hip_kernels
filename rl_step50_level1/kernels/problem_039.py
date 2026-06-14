import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

l2norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void l2norm_kernel(const float* x, float* out, int batch_size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        float sum_sq = 0.0f;
        // Calculate the sum of squares for the current row
        for (int j = 0; j < dim; ++j) {
            float val = x[idx * dim + j];
            sum_sq += val * val;
        }
        // Calculate the L2 norm (Euclidean norm) as the square root of the sum of squares
        float norm = sqrtf(sum_sq);
        
        // Handle the case where the norm is zero to avoid division by zero
        if (norm == 0.0f) {
            // If the norm is zero, the normalized vector will be all zeros.
            // We can simply set the first element to 1.0f and the rest to 0.0f,
            // as any scalar multiple of a zero vector is still a zero vector.
            // This is a common convention for handling zero vectors in normalization.
            out[idx * dim] = 1.0f; // Set the first element to 1.0f
            for (int j = 1; j < dim; ++j) {
                out[idx * dim + j] = 0.0f; // Set the rest of the elements to 0.0f
            }
        } else {
            // If the norm is non-zero, divide each element by the norm
            for (int j = 0; j < dim; ++j) {
                out[idx * dim + j] = x[idx * dim + j] / norm;
            }
        }
    }
}

torch::Tensor l2norm_hip(torch::Tensor x) {
    // Ensure the input tensor is on the CUDA device
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get dimensions of the input tensor
    int batch_size = x.size(0);
    int dim = x.size(1);

    // Create an output tensor with the same shape and type as the input
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    // Launch the HIP kernel
    l2norm_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),     // Input data pointer
        out.data_ptr<float>(),    // Output data pointer
        batch_size,              // Batch size
        dim                      // Dimension
    );

    return out;
}
"""

l2norm = load_inline(
    name="l2norm",
    cpp_sources=l2norm_cpp_source,
    functions=["l2norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs L2 normalization using a custom HIP kernel."""
    def __init__(self):
        super(ModelNew, self).__init__()
        self.l2norm = l2norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Applies L2 normalization to the input tensor using the custom HIP kernel.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, dim).

        Returns:
            torch.Tensor: Output tensor with L2 normalization applied, same shape as input.
        """
        return self.l2norm.l2norm_hip(x)

batch_size = 32768
# choose dim so total <2^31
dim = 65535

def get_inputs():
    x = torch.rand(batch_size, dim)
    return [x]

def get_init_inputs():
    return []