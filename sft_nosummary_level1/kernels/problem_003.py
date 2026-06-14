markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

batched_matmul_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, though generally avoid in kernels

__global__ void batched_matmul_kernel(const float* A, const float* B, float* C, int batch_size, int m, int k, int n) {
    // Each thread computes one element of the output matrix C.
    // The global index 'idx' corresponds to the linear index of C.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total elements in the output tensor C
    long long total_elements_C = (long long)batch_size * m * n;

    if (idx < total_elements_C) {
        // Decompose 'idx' into (batch_idx, i, j) for C[batch_idx][i][j]
        // batch_idx ranges from 0 to batch_size-1
        // i ranges from 0 to m-1
        // j ranges from 0 to n-1
        int batch_idx = idx / ((long long)m * n);
        int temp = idx % ((long long)m * n);
        int i = temp / n;
        int j = temp % n;

        float sum = 0.0f;
        // Compute C[batch_idx][i][j] = sum(A[batch_idx][i][l] * B[batch_idx][l][j]) for l from 0 to k-1
        for (int l = 0; l < k; ++l) {
            // A is (batch_size, m, k) -> A[batch_idx][i][l]
            // B is (batch_size, k, n) -> B[batch_idx][l][j]
            // Linear index for A: batch_idx * (m*k) + i * k + l
            // Linear index for B: batch_idx * (k*n) + l * n + j
            sum += A[(long long)batch_idx * m * k + (long long)i * k + l] * B[(long long)batch_idx * k * n + (long long)l * n + j];
        }
        C[(long long)batch_idx * m * n + (long long)i * n + j] = sum;
    }
}

torch::Tensor batched_matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the correct device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    // Basic dimension checks
    TORCH_CHECK(B.size(0) == batch_size, "Batch sizes must match for A and B");
    TORCH_CHECK(A.size(2) == B.size(1), "Inner dimensions (k) must match for matrix multiplication");

    // Create the output tensor C with the correct shape and options (dtype, device) as A
    auto C = torch::empty({batch_size, m, n}, A.options());

    // Kernel launch parameters
    // Calculate total number of elements in the output tensor C
    long long total_elements_C = (long long)batch_size * m * n;
    const int block_size = 256; // A common and generally efficient block size
    const int num_blocks = (total_elements_C + block_size - 1) / block_size;

    // Launch the HIP kernel
    hipLaunchKernelGGL(batched_matmul_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
                       batch_size, m, k, n);

    return C;
}
"""

batched_matmul = load_inline(
    name="batched_matmul",
    cpp_sources=batched_matmul_cpp_source,
    functions=["batched_matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.batched_matmul = batched_matmul

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.batched_matmul.batched_matmul_hip(A, B)