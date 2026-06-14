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

// Kernel for matrix multiplication C = A * B
// A: M x K matrix
// B: K x N matrix
// C: M x N matrix
// This kernel uses a simple tiling approach for parallelization.
__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block dimensions for shared memory tiles
    // These dimensions are chosen to fit well within typical L1/L2 cache sizes
    // and to provide good occupancy on most AMD GPUs.
    const int TILE_DIM_A = 16; // Threads per tile along M dimension for A
    const int TILE_DIM_B = 16; // Threads per tile along N dimension for B
    const int TILE_DIM_C = 16; // Threads per tile along M dimension for C (and N for C)

    // Global row and column indices for the C matrix element this thread is responsible for
    int global_row_c = blockIdx.y * TILE_DIM_C + threadIdx.y;
    int global_col_c = blockIdx.x * TILE_DIM_C + threadIdx.x;

    // Accumulator for the C element this thread computes
    float Cvalue = 0.0f;

    // Shared memory for tiles of A and B
    // These tiles are loaded from global memory and reused by threads within the block.
    // The size of these arrays should match TILE_DIM_* constants above.
    __shared__ float As[TILE_DIM_A][TILE_DIM_C];
    __shared__ float Bs[TILE_DIM_C][TILE_DIM_B];

    // Loop over the K dimension in chunks of TILE_DIM_C
    // Each iteration processes a "slab" of A and B that contributes to the C tile.
    for (int k_idx = 0; k_idx < K; k_idx += TILE_DIM_C) {
        // Load a tile from matrix A into shared memory As
        // Each thread loads one element from global memory A.
        // A's element at (global_row_c, k_idx + threadIdx.x) goes into As[threadIdx.y][threadIdx.x]
        if (global_row_c < M && (k_idx + threadIdx.x) < K) {
            As[threadIdx.y][threadIdx.x] = A[global_row_c * K + (k_idx + threadIdx.x)];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Load a tile from matrix B into shared memory Bs
        // Each thread loads one element from global memory B.
        // B's element at ((k_idx + threadIdx.y), global_col_c) goes into Bs[threadIdx.y][threadIdx.x]
        if ((k_idx + threadIdx.y) < K && global_col_c < N) {
            Bs[threadIdx.y][threadIdx.x] = B[(k_idx + threadIdx.y) * N + global_col_c];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Synchronize all threads in the block.
        // This ensures that all elements of As and Bs tiles are fully loaded into shared memory
        // before any thread starts using them for computation.
        __syncthreads();

        // Perform the dot product for the current tile using shared memory data.
        // Each thread calculates its contribution to Cvalue by summing products
        // of corresponding elements from the As and Bs tiles.
        for (int t = 0; t < TILE_DIM_C; ++t) {
            Cvalue += As[threadIdx.y][t] * Bs[t][threadIdx.x];
        }

        // Synchronize all threads in the block again.
        // This ensures all threads have finished their computation for the current C tile
        // before moving on to the next slab of A and B.
        __syncthreads();
    }

    // Write the accumulated Cvalue to the global memory location for C[global_row_c][global_col_c].
    // Only write if the global indices are within the bounds of the C matrix.
    if (global_row_c < M && global_col_c < N) {
        C[global_row_c * N + global_col_c] = Cvalue;
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure inputs are on the correct device (HIP/CUDA) and are contiguous.
    // Contiguity simplifies indexing in the kernel.
    A = A.contiguous().to(A.device());
    B = B.contiguous().to(B.device());

    // Get dimensions from the input tensors.
    // For matrix multiplication C = A * B:
    // A: M x K
    // B: K x N
    // C: M x N
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(1);

    // Basic checks for matrix multiplication validity
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor");
    TORCH_CHECK(A.size(1) == B.size(0), "Matrix dimensions mismatch for multiplication");

    // Create the output tensor C with the same options (dtype, device) as A.
    // Using A.options() ensures it's on the correct device and has the right dtype (e.g., float).
    auto C = torch::empty({M, N}, A.options());

    // Define block and grid dimensions for the kernel launch.
    // Block dimensions are chosen to match the tile sizes used in the kernel.
    // Grid dimensions cover the entire C matrix.
    const int TILE_DIM_C = 16; // Matches TILE_DIM_C in the kernel
    dim3 block_dim(TILE_DIM_C, TILE_DIM_C); // Each block computes a TILE_DIM_C x TILE_DIM_C submatrix of C
    dim3 grid_dim(
        (N + TILE_DIM_C - 1) / TILE_DIM_C, // Number of blocks along X (columns of C)
        (M + TILE_DIM_C - 1) / TILE_DIM_C  // Number of blocks along Y (rows of C)
    );

    // Launch the HIP kernel.
    // Arguments:
    // 1. Kernel function pointer
    // 2. Grid dimensions
    // 3. Block dimensions
    // 4. Amount of shared memory to allocate per block (0 for static shared memory used in the kernel)
    // 5. Stream (hipStream_t, 0 for default stream)
    // 6+. Kernel arguments (passed by value or pointer)
    hipLaunchKernelGGL(matmul_kernel, grid_dim, block_dim, 0, 0,
                       A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, K, N);

    return C;
}
"""

matmul_hip_extension = load_inline(
    name="matmul_hip_extension",
    cpp_sources=matmul_cpp_source,
    functions=["matmul_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_hip_extension = matmul_hip_extension

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.matmul_hip_extension.matmul_hip(A, B)