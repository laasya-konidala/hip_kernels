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

__global__ void tensor_matrix_mul_kernel(const float* A_ptr, const float* B_ptr, float* C_ptr,
                                         int b_dim, int i_dim, int j_dim, int l_dim, int k_dim) {
    // Each thread computes one element of the output tensor C.
    // The total number of elements in C is b_dim * i_dim * j_dim * k_dim.
    long long total_elements_C = (long long)b_dim * i_dim * j_dim * k_dim;
    long long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements_C) {
        // Decompose the linear index 'idx' into its b, i, j, k components.
        // These calculations assume row-major ordering for a flattened tensor.
        long long current_idx = idx;
        int k = current_idx % k_dim;
        current_idx /= k_dim;
        int j = current_idx % j_dim;
        current_idx /= j_dim;
        int i = current_idx % i_dim;
        current_idx /= i_dim;
        int b = current_idx;

        float sum = 0.0f;
        // C[b, i, j, k] = sum_l A[b, i, j, l] * B[l, k]
        // This loop iterates over 'l', which is the common dimension between A and B.
        for (int l = 0; l < l_dim; ++l) {
            // Calculate the linear index for A[b, i, j, l].
            // A's shape is (b_dim, i_dim, j_dim, l_dim).
            long long A_linear_idx = (long long)b * i_dim * j_dim * l_dim +
                                      (long long)i * j_dim * l_dim +
                                      (long long)j * l_dim +
                                      (long long)l;
            // Calculate the linear index for B[l, k].
            // B's shape is (l_dim, k_dim).
            long long B_linear_idx = (long long)l * k_dim + (long long)k;

            sum += A_ptr[A_linear_idx] * B_ptr[B_linear_idx];
        }
        // Store the computed sum in the output tensor C.
        // C's shape is (b_dim, i_dim, j_dim, k_dim).
        long long C_linear_idx = idx;
        C_ptr[C_linear_idx] = sum;
    }
}

torch::Tensor tensor_matrix_mul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous.
    // Contiguous memory layout simplifies indexing in the kernel.
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors.
    // A: (b, i, j, l)
    // B: (l, k)
    int b_dim = A.size(0);
    int i_dim = A.size(1);
    int j_dim = A.size(2);
    int l_dim = A.size(3); // Common dimension with B
    int k_dim = B.size(1); // Output dimension for C

    // Create the output tensor C with the correct shape and data type.
    // It will have the same device and data type as input A.
    auto C = torch::empty({b_dim, i_dim, j_dim, k_dim}, A.options());

    // Define block and grid dimensions for kernel launch.
    // A common block size for element-wise kernels is 256 or 1024.
    const int block_size = 256;
    long long total_elements_C = (long long)b_dim * i_dim * j_dim * k_dim;
    int num_blocks = (total_elements_C + block_size - 1) / block_size;

    // Launch the HIP kernel.
    hipLaunchKernelGGL(tensor_matrix_mul_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0, // 0 for shared_mem, 0 for default stream
                       A.data_ptr<float>(), // Pointer to A's data
                       B.data_ptr<float>(), // Pointer to B's data
                       C.data_ptr<float>(), // Pointer to C's data
                       b_dim, i_dim, j_dim, l_dim, k_dim);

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