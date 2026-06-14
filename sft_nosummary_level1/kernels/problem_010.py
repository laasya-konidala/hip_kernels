markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

tensor_matrix_mul_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, though generally avoid in kernels

__global__ void tensor_matrix_mul_kernel(const float* A, const float* B, float* C, int N, int M, int K, int L) {
    // Each thread computes one element of the output tensor C.
    // The global index 'idx' corresponds to the flattened index of C.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total elements in the output tensor C
    long long total_elements_C = (long long)N * M * L;

    if (idx < total_elements_C) {
        // Decompose the flattened index 'idx' into its N, M, L components
        // Assuming row-major storage for C, so L is the fastest varying dimension
        long long temp_idx = idx;
        int l = temp_idx % L;
        temp_idx /= L;
        int m = temp_idx % M;
        temp_idx /= M;
        int n = temp_idx;

        float sum = 0.0f;
        // Compute C[n][m][l] = sum_k A[n][m][k] * B[k][l]
        // A is (N, M, K), B is (K, L)
        // A[n][m][k] is accessed as n * M * K + m * K + k
        // B[k][l] is accessed as k * L + l
        for (int k = 0; k < K; ++k) {
            sum += A[(long long)n * M * K + (long long)m * K + k] * B[(long long)k * L + l];
        }
        C[idx] = sum;
    }
}

torch::Tensor tensor_matrix_mul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the correct device and are contiguous
    // Contiguous memory layout simplifies indexing in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int N = A.size(0);
    int M = A.size(1);
    int K = A.size(2);
    int L = B.size(1);

    // Validate shapes
    TORCH_CHECK(A.dim() == 3, "Tensor A must be 3-dimensional");
    TORCH_CHECK(B.dim() == 2, "Tensor B must be 2-dimensional");
    TORCH_CHECK(A.size(2) == B.size(0), "Dimension mismatch for multiplication: A.size(2) != B.size(0)");

    // Create the output tensor C with the correct shape and options (dtype, device) as A
    auto C = torch::empty({N, M, L}, A.options());

    // Calculate kernel launch parameters
    long long total_elements_C = (long long)N * M * L;
    const int block_size = 256; // A common and generally efficient block size
    const int num_blocks = (total_elements_C + block_size - 1) / block_size;

    // Launch the HIP kernel
    hipLaunchKernelGGL(tensor_matrix_mul_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
                       N, M, K, L);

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