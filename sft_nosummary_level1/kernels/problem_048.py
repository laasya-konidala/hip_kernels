import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

mean_reduction_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fdividef

__global__ void mean_reduction_kernel(const float* x, float* out, int N, int M, int D, int reduce_dim) {
    // N, M, D are the dimensions of the input tensor.
    // reduce_dim is the dimension to reduce over (0, 1, or 2).
    // N_out, M_out, D_out are the dimensions of the output tensor.
    // For reduce_dim=0, output shape is (M, D)
    // For reduce_dim=1, output shape is (N, D)
    // For reduce_dim=2, output shape is (N, M)

    int N_out, M_out, D_out;
    if (reduce_dim == 0) {
        N_out = 1; M_out = M; D_out = D;
    } else if (reduce_dim == 1) {
        N_out = N; M_out = 1; D_out = D;
    } else { // reduce_dim == 2
        N_out = N; M_out = M; D_out = 1;
    }

    // Calculate global index for the output tensor
    int idx_out = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = N_out * M_out * D_out;

    if (idx_out < total_elements_out) {
        // Decompose idx_out into N_out, M_out, D_out coordinates
        int d_out = idx_out % D_out;
        int m_out = (idx_out / D_out) % M_out;
        int n_out = idx_out / (D_out * M_out);

        float sum = 0.0f;
        int elements_to_sum;

        if (reduce_dim == 0) {
            elements_to_sum = N;
            for (int n = 0; n < N; ++n) {
                int idx_in = n * M * D + m_out * D + d_out;
                sum += x[idx_in];
            }
        } else if (reduce_dim == 1) {
            elements_to_sum = M;
            for (int m = 0; m < M; ++m) {
                int idx_in = n_out * M * D + m * D + d_out;
                sum += x[idx_in];
            }
        } else { // reduce_dim == 2
            elements_to_sum = D;
            for (int d = 0; d < D; ++d) {
                int idx_in = n_out * M * D + m_out * D + d;
                sum += x[idx_in];
            }
        }

        // Calculate mean by dividing sum by the number of elements summed
        out[idx_out] = fdividef(sum, elements_to_sum);
    }
}

torch::Tensor mean_reduction_hip(torch::Tensor x, int reduce_dim) {
    // Ensure input is on CUDA device
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get input dimensions
    TORCH_CHECK(x.dim() == 3, "Input tensor must be 3-dimensional.");
    int N = x.size(0);
    int M = x.size(1);
    int D = x.size(2);

    // Create output tensor with reduced dimension
    torch::Tensor out;
    if (reduce_dim == 0) {
        out = torch::empty({M, D}, x.options());
    } else if (reduce_dim == 1) {
        out = torch::empty({N, D}, x.options());
    } else { // reduce_dim == 2
        out = torch::empty({N, M}, x.options());
    }

    const int block_size = 256;
    const int total_elements_out = out.numel();
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    mean_reduction_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        N, M, D,
        reduce_dim
    );

    return out;
}
"""

mean_reduction = load_inline(
    name="mean_reduction",
    cpp_sources=mean_reduction_cpp_source,
    functions=["mean_reduction_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim: int):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.mean_reduction = mean_reduction

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Adjust dim for C++ indexing (PyTorch uses Python-style negative indexing)
        int dim_cpp = self.dim;
        if (dim_cpp < 0) {
            dim_cpp += x.dim();
        }
        return self.mean_reduction.mean_reduction_hip(x, dim_cpp)