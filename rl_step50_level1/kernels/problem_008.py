import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_irregular_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For ceilf

// Kernel for matrix multiplication C = A * B
// A: M x K matrix
// B: K x N matrix
// C: M x N matrix
// This kernel uses a tiling approach with block_size x block_size tiles.
// Each thread block computes a block_size x block_size tile of the output matrix C.
__global__ void matmul_irregular_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block index
    int block_row = blockIdx.y; // Row of the C-tile this block computes
    int block_col = blockIdx.x; // Column of the C-tile this block computes

    // Thread index within the block
    int thread_row = threadIdx.y; // Local row within the C-tile
    int thread_col = threadIdx.x; // Local column within the C-tile

    // Global row and column of C that this thread is responsible for computing
    int global_row_c = block_row * blockDim.y + thread_row;
    int global_col_c = block_col * blockDim.x + thread_col;

    // Accumulator for the C element this thread is responsible for
    float C_val = 0.0f;

    // Shared memory for tiles of A and B
    // These tiles are loaded from global memory and reused by all threads in the block.
    // The size of these arrays (blockDim.y x blockDim.x) is chosen to match the tile size.
    extern __shared__ float As[];
    extern __shared__ float Bs[];

    // Loop over the K dimension (inner dimension) in steps of blockDim.x (tile_size)
    // Each step processes a tile_size x tile_size sub-block of A and B.
    for (int k_idx = 0; k_idx < K; k_idx += blockDim.x) {
        // Load a tile from matrix A into shared memory (As)
        // Each thread loads one element.
        // A's element at (global_row_c, k_idx + thread_col) goes into As[thread_row][thread_col]
        if (global_row_c < M && (k_idx + thread_col) < K) {
            As[thread_row * blockDim.x + thread_col] = A[global_row_c * K + (k_idx + thread_col)];
        } else {
            // Pad with zeros if out of bounds to avoid reading invalid memory
            // and ensure correctness of multiplication (0 * anything = 0).
            As[thread_row * blockDim.x + thread_col] = 0.0f;
        }

        // Load a tile from matrix B into shared memory (Bs)
        // Each thread loads one element.
        // B's element at (k_idx + thread_row, global_col_c) goes into Bs[thread_row][thread_col]
        if ((k_idx + thread_row) < K && global_col_c < N) {
            Bs[thread_row * blockDim.x + thread_col] = B[(k_idx + thread_row) * N + global_col_c];
        } else {
            // Pad with zeros if out of bounds
            Bs[thread_row * blockDim.x + thread_col] = 0.0f;
        }

        // Synchronize all threads in the block to ensure both tiles are fully loaded
        // before any thread starts using them for computation.
        __syncthreads();

        // Perform the dot product for the current tile
        // Each thread computes its contribution to C_val by summing blockDim.x products.
        for (int t = 0; t < blockDim.x; ++t) {
            C_val += As[thread_row * blockDim.x + t] * Bs[t * blockDim.x + thread_col];
        }

        // Synchronize all threads in the block before the next iteration
        // to ensure all computations for the current tiles are complete
        // and shared memory is ready for the next tile loads.
        __syncthreads();
    }

    // Write the accumulated C_val to the global memory location for C[global_row_c][global_col_c]
    if (global_row_c < M && global_col_c < N) {
        C[global_row_c * N + global_col_c] = C_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor matmul_irregular_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    A = A.contiguous().cuda();
    B = B.contiguous().cuda();

    // Get dimensions from the input tensors
    int M = A.size(0); // Rows of A
    int K = A.size(1); // Columns of A, also rows of B (inner dimension)
    int N = B.size(1); // Columns of B

    // Create the output tensor C with shape (M, N) on the CUDA device
    auto C = torch::zeros({M, N}, A.options());

    // Define the tile size for the shared memory tiles.
    // A common choice is 16 or 32. Larger tiles might increase shared memory usage
    // but reduce global memory accesses per element.
    const int tile_size = 16; 

    // Block dimensions: each block computes a tile_size x tile_size portion of C.
    dim3 block_dim(tile_size, tile_size); 

    // Grid dimensions: calculate the number of blocks needed to cover the entire M x N output.
    // Use ceilf to ensure all elements are covered, even if dimensions are not multiples of tile_size.
    dim3 grid_dim(ceilf(N / static_cast<float>(tile_size)), ceilf(M / static_cast<float>(tile_size)));

    // Calculate the total shared memory size required per block.
    // This is 2 * tile_size * tile_size * sizeof(float) because we need
    // two tile_size x tile_size float arrays (As and Bs) in shared memory.
    size_t shared_mem_bytes = 2 * tile_size * tile_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    // It specifies the size of shared memory to allocate per block.
    hipLaunchKernelGGL(matmul_irregular_kernel,
                       grid_dim,
                       block_dim,
                       shared_mem_bytes, // Shared memory size in bytes
                       0,                // Stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N);

    return C;
}
"""

matmul_irregular = load_inline(
    name="matmul_irregular",
    cpp_sources=matmul_irregular_cpp_source,
    functions=["matmul_irregular_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_irregular = matmul_irregular

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.matmul_irregular.matmul_irregular_hip(A, B)