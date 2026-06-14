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

// Define tile dimension for shared memory usage
// A common choice is 16 or 32. 32 might be better for larger matrices and AMD GPUs.
#define TILE_DIM 32

__global__ void matmul_kernel(const float* A, const float* B, float* C, int N) {
    // Shared memory for tiles of A and B
    // These tiles are loaded from global memory and reused across threads.
    // Using shared memory reduces global memory access and exploits data locality.
    __shared__ float As[TILE_DIM][TILE_DIM];
    __shared__ float Bs[TILE_DIM][TILE_DIM];

    // Calculate the global row and column indices for the C matrix element
    // that this thread is responsible for computing.
    int C_row_global = blockIdx.y * TILE_DIM + threadIdx.y;
    int C_col_global = blockIdx.x * TILE_DIM + threadIdx.x;

    // Accumulator for the C[C_row_global][C_col_global] element.
    // This will sum up contributions from the inner product of A's row and B's column.
    float C_value = 0.0f;

    // Iterate over the K dimension (inner dimension of matrix multiplication)
    // in chunks of TILE_DIM. Each chunk contributes one element to the final C matrix.
    for (int k_idx = 0; k_idx < N; k_idx += TILE_DIM) {
        // Load a tile from matrix A into shared memory As.
        // Each thread loads one element from global memory A.
        // A[C_row_global][k_idx + threadIdx.x] is loaded into As[threadIdx.y][threadIdx.x].
        // The index `k_idx + threadIdx.x` corresponds to the column in A.
        // The index `C_row_global` corresponds to the row in A.
        // The bounds check ensures we don't access out-of-bounds elements if N is not a multiple of TILE_DIM.
        if (C_row_global < N && (k_idx + threadIdx.x) < N) {
            As[threadIdx.y][threadIdx.x] = A[C_row_global * N + (k_idx + threadIdx.x)];
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Load a tile from matrix B into shared memory Bs.
        // Each thread loads one element from global memory B.
        // B[k_idx + threadIdx.y][C_col_global] is loaded into Bs[threadIdx.y][threadIdx.x].
        // The index `k_idx + threadIdx.y` corresponds to the row in B.
        // The index `C_col_global` corresponds to the column in B.
        // The bounds check ensures we don't access out-of-bounds elements if N is not a multiple of TILE_DIM.
        if ((k_idx + threadIdx.y) < N && C_col_global < N) {
            Bs[threadIdx.y][threadIdx.x] = B[(k_idx + threadIdx.y) * N + C_col_global];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Synchronize all threads in the block.
        // This ensures that all elements of As and Bs tiles are fully loaded into shared memory
        // before any thread starts using them for computation.
        __syncthreads();

        // Perform the dot product for the current tile.
        // Each thread computes its contribution to C_value by summing products of elements
        // from the current As and Bs tiles.
        // As[threadIdx.y][i] accesses elements in the same row across the tile.
        // Bs[i][threadIdx.x] accesses elements in the same column across the tile.
        for (int i = 0; i < TILE_DIM; ++i) {
            C_value += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }

        // Synchronize all threads in the block again.
        // This ensures all threads have finished their computation for the current tile
        // before moving on to the next tile or writing the final result.
        __syncthreads();
    }

    // Write the accumulated C_value to the global memory location corresponding to C[C_row_global][C_col_global].
    // The bounds check ensures we don't write out-of-bounds elements if N is not a multiple of TILE_DIM.
    if (C_row_global < N && C_col_global < N) {
        C[C_row_global * N + C_col_global] = C_value;
    }
}

torch::Tensor matmul_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure inputs are on the correct device (HIP/CUDA) and are contiguous.
    // Contiguous memory layout simplifies indexing in the kernel.
    A = A.contiguous().to(A.device());
    B = B.contiguous().to(B.device());

    // Get the dimension N from the input tensors.
    // For square matrices, both dimensions should be equal.
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "Inputs must be 2D matrices.");
    TORCH_CHECK(A.size(0) == A.size(1) && B.size(0) == B.size(1) && A.size(0) == B.size(0),
                "Inputs must be square matrices of the same dimension.");
    int N = A.size(0);

    // Create the output tensor C, initialized to zeros, on the same device as A.
    // The output will have the same shape and data type as the inputs.
    auto C = torch::zeros({N, N}, A.options());

    // Define block and grid dimensions for the kernel launch.
    // Each thread block will compute a TILE_DIM x TILE_DIM sub-matrix of C.
    dim3 block_dim(TILE_DIM, TILE_DIM);
    dim3 grid_dim((N + TILE_DIM - 1) / TILE_DIM, (N + TILE_DIM - 1) / TILE_DIM);

    // Launch the HIP kernel.
    // Arguments:
    // 1. Kernel function pointer
    // 2. Grid dimensions (number of blocks in y, x)
    // 3. Block dimensions (number of threads per block in y, x)
    // 4. Amount of shared memory to allocate per block (0 for statically allocated shared memory)
    // 5. Stream (0 for default stream)
    // 6. Kernel arguments (passed by value or pointer)
    hipLaunchKernelGGL(matmul_kernel, grid_dim, block_dim, 0, 0,
                       A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), N);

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