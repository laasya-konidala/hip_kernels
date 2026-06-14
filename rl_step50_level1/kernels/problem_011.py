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

__global__ void tensor_matrix_mul_kernel(const float* A, const float* B, float* C, int b, int i, int j, int l, int k) {
    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total elements in the output tensor C
    int total_elements_C = b * i * j * k;

    if (idx < total_elements_C) {
        // Decompose idx into (b, i, j, k) coordinates
        int k_idx = idx % k;
        int temp = idx / k;
        int j_idx = temp % j;
        temp = temp / j;
        int i_idx = temp % i;
        int b_idx = temp / i;

        // Initialize sum for the current C[b_idx, i_idx, j_idx, k_idx] element
        float sum = 0.0f;

        // C[b, i, j, k] = sum_l A[b, i, j, l] * B[l, k]
        // For fixed (b_idx, i_idx, j_idx, k_idx), A's index is (b_idx, i_idx, j_idx, l_idx)
        // and B's index is (l_idx, k_idx).
        // A is (b, i, j, l), B is (l, k)
        // A's flattened index: b_idx * (i*j*l) + i_idx * (j*l) + j_idx * l + l_idx
        // B's flattened index: l_idx * k + k_idx

        // A's stride for l dimension: 1 (since it's the innermost dimension)
        // B's stride for l dimension: k (since k is the innermost dimension of B)

        // Loop over l dimension
        for (int l_idx = 0; l_idx < l; ++l_idx) {
            // Access A[b_idx, i_idx, j_idx, l_idx]
            float a_val = A[b_idx * (long long)i * j * l + (long long)i_idx * j * l + (long long)j_idx * l + l_idx];
            
            // Access B[l_idx, k_idx]
            float b_val = B[(long long)l_idx * k + k_idx];
            
            sum += a_val * b_val;
        }
        
        // Store the computed sum in the output tensor C
        C[idx] = sum;
    }
}

torch::Tensor tensor_matrix_mul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int b = A.size(0);
    int i = A.size(1);
    int j = A.size(2);
    int l_A = A.size(3); // 'l' dimension for tensor A
    int l_B = B.size(0); // 'l' dimension for matrix B
    int k = B.size(1);   // 'k' dimension for matrix B

    // Check for dimension mismatches
    TORCH_CHECK(l_A == l_B, "The 'l' dimension of A (", l_A, ") must match the 'l' dimension of B (", l_B, ") for multiplication.");

    // Create the output tensor C with shape (b, i, j, k)
    auto C = torch::zeros({b, i, j, k}, A.options());

    // Get the total number of elements in the output tensor
    int total_elements_C = b * i * j * k;

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_elements_C + block_size - 1) / block_size;

    // Launch the HIP kernel
    tensor_matrix_mul_kernel<<<num_blocks, block_size>>>(
        A.data_ptr<float>(),     // Pointer to data of tensor A
        B.data_ptr<float>(),    // Pointer to data of matrix B
        C.data_ptr<float>(),    // Pointer to data of output tensor C
        b, i, j, l_A, k          // Dimensions passed to the kernel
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