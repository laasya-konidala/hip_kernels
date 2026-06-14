import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

tensor_matrix_mul_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void tensor_matrix_mul_kernel(const float* A, const float* B, float* C, int N, int M, int K, int L) {
    // Block index
    int block_idx_x = blockIdx.x;
    int block_idx_y = blockIdx.y;

    // Thread index within the block
    int thread_idx_x = threadIdx.x;
    int thread_idx_y = threadIdx.y;

    // Global row and column index for the output tensor C
    int global_row = block_idx_y * blockDim.y + thread_idx_y;
    int global_col = block_idx_x * blockDim.x + thread_idx_x;

    // Check bounds to ensure we are within the output tensor dimensions
    if (global_row < M && global_col < L) {
        // Initialize the accumulator for the dot product
        float sum = 0.0f;

        // Each thread computes one element of the output tensor C.
        // C[n][m][l] = sum_k (A[n][m][k] * B[k][l])
        // For a fixed (n, m, l), this is a dot product of A's (m, k) row and B's (k, l) column.
        // Since A is (N, M, K) and B is (K, L), we need to sum over K.
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            // Calculate the linear index for A[n][m][k] and B[k][l]
            // A is (N, M, K), so its linear index for (m, k) is m * K + k
            // B is (K, L), so its linear index for (k, l) is k * L + l
            float a_val = A[global_row * K + k_idx];
            float b_val = B[k_idx * L + global_col];
            sum += a_val * b_val;
        }
        // Store the computed sum in the output tensor C
        // C is (N, M, L), so its linear index for (m, l) is m * L + l
        C[global_row * L + global_col] = sum;
    }
}

torch::Tensor tensor_matrix_mul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous().cuda();
    B = B.contiguous().cuda();

    // Get dimensions from the input tensors
    int N = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int L = B.size(1);

    // Create the output tensor C with shape (M, L)
    // The N dimension is "contracted" out in the matmul operation
    auto C = torch::zeros({M, L}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover all elements of the output tensor C (M x L)
    dim3 grid_size( (L + block_size.x - 1) / block_size.x, // Number of blocks in X-direction for L columns
                    (M + block_size.y - 1) / block_size.y ); // Number of blocks in Y-direction for M rows

    // Launch the HIP kernel
    // The kernel expects pointers to the data, and the dimensions N, M, K, L.
    // Since the kernel computes C[m][l], we pass M and L as the row and column dimensions.
    tensor_matrix_mul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),     // Pointer to data of A (N, M, K)
        B.data_ptr<float>(),    // Pointer to data of B (K, L)
        C.data_ptr<float>(),    // Pointer to data of C (M, L)
        N, M, K, L               // Dimensions
    );

    return C;
}
"""

tensor_matrix_mul = load_inline(
    name="tensor_matrix_mul",
    cpp_sources=tensor_matrix_mul_cpp_source,
    functions=["tensor_matrix_mul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tensor_matrix_mul = tensor_matrix_mul

    def forward(self, A, B):
        return self.tensor_matrix_mul.tensor_matrix_mul_hip(A, B)