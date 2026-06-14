markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, though generally avoid in kernels

// Define tile dimensions for shared memory usage
// TILE_DIM x TILE_DIM threads compute a TILE_DIM x TILE_DIM block of the output matrix
#define TILE_DIM 32

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Thread index within the block
    int tx = threadIdx.x; // Column index within the block (0 to TILE_DIM-1)
    int ty = threadIdx.y; // Row index within the block (0 to TILE_DIM-1)

    // Global row and column for the current C element this thread is responsible for
    int global_row_c = blockIdx.y * TILE_DIM + ty; // Row index in the output matrix C
    int global_col_c = blockIdx.x * TILE_DIM + tx; // Column index in the output matrix C

    // Accumulator for the C[global_row_c][global_col_c] element
    float Cvalue = 0.0f;

    // Shared memory for tiles of A and B
    // These tiles are loaded from global memory and reused by all threads in the block
    // The size of these arrays must be known at compile time, hence the TILE_DIM macro.
    __shared__ float As[TILE_DIM][TILE_DIM]; 
    __shared__ float Bs[TILE_DIM][TILE_DIM];

    // Iterate over the K dimension (inner dimension) in chunks of TILE_DIM
    // Each iteration processes a TILE_DIM x TILE_DIM sub-block of A and B
    // that contributes to the Cvalue for the current thread's global_row_c, global_col_c.
    for (int k_idx = 0; k_idx < K; k_idx += TILE_DIM) {
        // Load a tile from matrix A into shared memory As
        // As[ty][tx] corresponds to A[global_row_c][k_idx + tx]
        // Check bounds to handle cases where M or K are not multiples of TILE_DIM
        if (global_row_c < M && (k_idx + tx) < K) {
            As[ty][tx] = A[global_row_c * K + (k_idx + tx)];
        } else {
            As[ty][tx] = 0.0f; // Pad with zeros if out of bounds
        }

        // Load a tile from matrix B into shared memory Bs
        // Bs[ty][tx] corresponds to B[(k_idx + ty) * N + global_col_c]
        // Check bounds to handle cases where K or N are not multiples of TILE_DIM
        if ((k_idx + ty) < K && global_col_c < N) {
            Bs[ty][tx] = B[(k_idx + ty) * N + global_col_c];
        } else {
            Bs[ty][tx] = 0.0f; // Pad with zeros if out of bounds
        }

        // Synchronize all threads in the block
        // This ensures that all elements of As and Bs tiles are loaded into shared memory
        // before any thread starts using them for computation.
        __syncthreads();

        // Perform the dot product for the current tile
        // Cvalue += As[ty][i] * Bs[i][tx] for i from 0 to TILE_DIM-1
        // This computes a partial sum for C[global_row_c][global_col_c] using the loaded tiles.
        for (int i = 0; i < TILE_DIM; ++i) {
            Cvalue += As[ty][i] * Bs[i][tx];
        }

        // Synchronize all threads in the block again
        // This ensures all threads have finished their computation for the current tile
        // before moving on to the next tile or writing the final result.
        __syncthreads();
    }

    // Write the accumulated Cvalue to the global memory location for C[global_row_c][global_col_c]
    // Only write if the global indices are within the bounds of the output matrix C.
    if (global_row_c < M && global_col_c < N) {
        C[global_row_c * N + global_col_c] = Cvalue;
    }
}

torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure inputs are on the correct device (HIP/CUDA) and are contiguous
    // Contiguous memory layout simplifies indexing in the kernel.
    A = A.contiguous().to(A.device());
    B = B.contiguous().to(B.device());

    // Get dimensions from the input tensors
    int M = A.size(0); // Rows of A
    int K = A.size(1); // Columns of A, also rows of B
    int N = B.size(1); // Columns of B

    // Basic dimension checks (optional but good practice)
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor");
    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch for multiplication");

    // Create the output tensor C with the same options (dtype, device) as A
    auto C = torch::empty({M, N}, A.options());

    // Define block and grid dimensions for the kernel launch
    // Block size: TILE_DIM x TILE_DIM threads
    dim3 block_dim(TILE_DIM, TILE_DIM);
    // Grid size: (num_blocks_x, num_blocks_y)
    // num_blocks_x = ceil(N / TILE_DIM)
    // num_blocks_y = ceil(M / TILE_DIM)
    dim3 grid_dim((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);

    // Launch the HIP kernel
    hipLaunchKernelGGL(matmul_kernel,
                       grid_dim,
                       block_dim,
                       0, // Amount of shared memory to allocate dynamically (0 for static shared memory)
                       0, // Stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N);

    return C;
}
"""

matmul = load_inline(
    name="matmul",
    cpp_sources=matmul_cpp_source,
    functions=["matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul = matmul

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.matmul.matmul_hip(A, B)