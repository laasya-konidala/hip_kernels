import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_transposed_a_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void matmul_transposed_a_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // A: (K, M) - transposed
    // B: (K, N)
    // C: (M, N)

    // Calculate global row and column index for C
    int row_c = blockIdx.y * blockDim.y + threadIdx.y;
    int col_c = blockIdx.x * blockDim.x + threadIdx.x;

    // Check bounds to ensure we are within the C matrix dimensions
    if (row_c < M && col_c < N) {
        float sum = 0.0f;
        // Perform dot product for C[row_c][col_c]
        // This computes the sum of A[row_c][k] * B[k][col_c] for k from 0 to K-1
        // Since A is (K, M) and transposed, A[row_c][k] is A[k][row_c] in its original form.
        // B[k][col_c] is B[k][col_c] in its original form.
        for (int k = 0; k < K; ++k) {
            sum += A[k * M + row_c] * B[k * N + col_c];
        }
        C[row_c * N + col_c] = sum;
    }
}

torch::Tensor matmul_transposed_a_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(1); // Columns of A (rows of A.T)
    int K = A.size(0); // Rows of A (columns of A.T)
    int N = B.size(1); // Columns of B

    // Create the output tensor C with shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Get raw pointers to the tensor data
    const float* A_ptr = A.data_ptr<float>();
    const float* B_ptr = B.data_ptr<float>();
    float* C_ptr = C.data_ptr<float>();

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover all elements of C
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, // Grid X for N columns
                    (M + block_size.y - 1) / block_size.y ); // Grid Y for M rows

    // Launch the HIP kernel
    matmul_transposed_a_kernel<<<grid_size, block_size>>>(A_ptr, B_ptr, C_ptr, M, K, N);

    return C;
}
"""

matmul_transposed_a = load_inline(
    name="matmul_transposed_a",
    cpp_sources=matmul_transposed_a_cpp_source,
    functions=["matmul_transposed_a_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_transposed_a = matmul_transposed_a

    def forward(self, A, B):
        return self.matmul_transposed_a.matmul_transposed_a_hip(A, B)

M = 1024 * 2
K = 4096 * 2
N = 2048 * 2

def get_inputs():
    A = torch.rand(K, M)
    B = torch.rand(K, N)
    return [A, B]

def get_init_inputs():
    return []