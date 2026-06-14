markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matvec_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, though generally avoid in kernels

__global__ void matvec_kernel(const float* A, const float* B, float* C, int M, int K) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y; // Row index for output vector C (0 to M-1)

    if (m_idx < M) {
        float sum = 0.0f;
        // Each thread computes one element of the dot product for C[m_idx]
        // This loop iterates K times, where K is the number of columns in A and rows in B
        for (int k = 0; k < K; ++k) {
            // A is M x K, B is K x 1
            // C[m_idx] = sum(A[m_idx][k] * B[k][0])
            // Flattened index for A[m_idx][k] is m_idx * K + k
            // Flattened index for B[k][0] is k (since it's a column vector)
            sum += A[m_idx * K + k] * B[k];
        }
        C[m_idx] = sum;
    }
}

torch::Tensor matvec_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the correct device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0); // Number of rows in A
    int K = A.size(1); // Number of columns in A (and number of rows in B)
    // B.size(0) should be K, B.size(1) should be 1 for a valid matrix-vector multiplication

    // Create the output tensor C with shape (M, 1)
    auto C = torch::zeros({M, 1}, A.options());

    // Define kernel launch parameters
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    const int block_size_x = 32; // Threads per block in X dimension
    const int block_size_y = 32; // Threads per block in Y dimension
    dim3 block_dim(block_size_x, block_size_y);
    
    // Calculate grid dimensions to cover all M rows
    // Grid dimensions are (grid_x, grid_y)
    // grid_y should be enough to cover M rows, so grid_y = (M + block_size_y - 1) / block_size_y
    dim3 grid_dim((K + block_size_x - 1) / block_size_x, (M + block_size_y - 1) / block_size_y);

    // Launch the HIP kernel
    hipLaunchKernelGGL(matvec_kernel,
                       grid_dim,
                       block_dim,
                       0, // Amount of shared memory to allocate (0 for this kernel as no shared memory is used)
                       0, // Stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M,
                       K);

    return C;
}
"""

matvec = load_inline(
    name="matvec",
    cpp_sources=matvec_cpp_source,
    functions=["matvec_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matvec = matvec

    def forward(self, A, B):
        return self.matvec.matvec_hip(A, B)