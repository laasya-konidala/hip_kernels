import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

batched_matmul_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void batched_matmul_kernel(const float* A, const float* B, float* C, int batch_size, int m, int k, int n) {
    // Each block computes a tile of the output matrix C for a specific batch.
    // Each thread within the block computes one element of the output matrix C.
    
    // Calculate the global row and column indices for the current thread.
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if the thread is within the bounds of the output matrix.
    if (row < m && col < n) {
        // Each thread calculates its contribution to the element C[batch][row][col].
        // This is done by summing the products of corresponding elements from A and B.
        // C[batch][row][col] = sum(A[batch][row][i] * B[batch][i][col]) for i from 0 to k-1

        // Shared memory for tiles of A and B.
        // These tiles are loaded from global memory and reused by all threads in the block.
        // The size of these tiles (16x16) is a common optimization for matrix multiplication.
        // Larger tiles can reduce global memory accesses but increase shared memory usage.
        __shared__ float As[16][16];
        __shared__ float Bs[16][16];

        // Accumulator for the current element C[batch][row][col].
        float Cvalue = 0.0f;

        // The number of tiles along the k dimension (inner dimension) for a single batch.
        // Each block processes one tile of C, and this loop iterates over the k dimension.
        int num_k_tiles = (k + 15) / 16; 

        // Loop over the k dimension (inner dimension) in tiles of 16.
        // Each iteration processes a 16x16 sub-block of the multiplication.
        for (int t = 0; t < num_k_tiles; ++t) {
            // Calculate the global column index for the current tile of A.
            // A's tile column index is t * 16 (since tiles are 16 elements wide).
            int A_col_idx = t * 16 + threadIdx.x;

            // Calculate the global row index for the current tile of B.
            // B's tile row index is t * 16 (since tiles are 16 elements tall).
            int B_row_idx = t * 16 + threadIdx.y;

            // Load a tile from matrix A into shared memory (As).
            // Each thread loads one element from global memory A[batch][row][A_col_idx] into As[threadIdx.y][threadIdx.x].
            // A's element index is batch * (m * k) + row * k + A_col_idx.
            if (A_col_idx < k) {
                As[threadIdx.y][threadIdx.x] = A[batch_size * m * k + row * k + A_col_idx];
            } else {
                // Pad with zeros if out of bounds to avoid reading invalid memory.
                As[threadIdx.y][threadIdx.x] = 0.0f;
            }

            // Load a tile from matrix B into shared memory (Bs).
            // Each thread loads one element from global memory B[batch][B_row_idx][col] into Bs[threadIdx.y][threadIdx.x].
            // B's element index is batch * (k * n) + B_row_idx * n + col.
            if (B_row_idx < k) {
                Bs[threadIdx.y][threadIdx.x] = B[batch_size * k * n + B_row_idx * n + col];
            } else {
                // Pad with zeros if out of bounds to avoid reading invalid memory.
                Bs[threadIdx.y][threadIdx.x] = 0.0f;
            }

            // Synchronize all threads in the block to ensure both tiles are fully loaded into shared memory
            // before any thread starts using them for computation.
            __syncthreads();

            // Perform the dot product for the current tile.
            // Each thread calculates its contribution to Cvalue by summing 16 products.
            // As[threadIdx.y][i] accesses elements in the current row of As.
            // Bs[i][threadIdx.x] accesses elements in the current column of Bs.
            for (int i = 0; i < 16; ++i) {
                Cvalue += As[threadIdx.y][i] * Bs[i][threadIdx.x];
            }

            // Synchronize all threads in the block before the next iteration
            // to ensure all computations for the current tiles are complete
            // and shared memory is ready for the next tile loads.
            __syncthreads();
        }

        // Store the accumulated Cvalue into the global memory location for C[batch][row][col].
        // The index for C is batch * (m * n) + row * n + col.
        C[batch_size * m * n + row * n + col] = Cvalue;
    }
}

torch::Tensor batched_matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the GPU device before kernel launch.
    A = A.cuda();
    B = B.cuda();

    // Get dimensions from the input tensors.
    // A: (batch_size, m, k)
    // B: (batch_size, k, n)
    int batch_size = A.size(0);
    int m = A.size(1);
    int k = A.size(2);
    int n = B.size(2);

    // Create the output tensor C with shape (batch_size, m, n) and move it to the GPU.
    auto C = torch::zeros({batch_size, m, n}, A.options()).cuda();

    // Define block and grid dimensions for the kernel launch.
    // Each block processes a 16x16 tile of the output matrix C for a specific batch.
    dim3 block_size(16, 16); 
    dim3 grid_size((n + 15) / 16, (m + 15) / 16); 

    // Launch the HIP kernel for batched matrix multiplication.
    // The kernel is launched for each batch, with grid_size blocks per batch.
    for (int batch = 0; batch < batch_size; ++batch) {
        // Offset pointers to the current batch's data.
        const float* A_batch_ptr = A.data_ptr<float>() + batch * m * k;
        const float* B_batch_ptr = B.data_ptr<float>() + batch * k * n;
        float* C_batch_ptr = C.data_ptr<float>() + batch * m * n;

        // Launch the kernel for the current batch.
        batched_matmul_kernel<<<grid_size, block_size>>>(
            A_batch_ptr, B_batch_ptr, C_batch_ptr, 1, m, k, n
        );
    }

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

    def forward(self, A, B):
        return self.batched_matmul.batched_matmul_hip(A, B)