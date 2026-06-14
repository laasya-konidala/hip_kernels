markdown
import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_transpose_a_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf debugging, remove in production
#include <cstdlib> // For exit, remove in production

// Kernel for C = A^T * B
// A is (M, K)
// B is (K, N)
// C is (M, N)
// This kernel uses a tiling strategy for shared memory optimization.
// Each thread block computes a tile of the output matrix C.
__global__ void matmul_transpose_a_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Define tile dimensions for shared memory usage
    // TILE_DIM should ideally be a multiple of warp size (32) and small enough to fit in shared memory
    // Let's assume TILE_DIM = 32 for simplicity, which means each thread block computes a 32x32 tile of C.
    const int TILE_DIM = 32; 

    // Shared memory for A and B tiles
    // These tiles will be loaded from global memory and reused by threads within the block.
    // The size of these arrays is TILE_DIM * TILE_DIM, but they are declared as TILE_DIM * (TILE_DIM + 1)
    // to ensure proper alignment and avoid bank conflicts in shared memory access patterns.
    // The extra column in B's shared memory tile is often used for padding or to handle edge cases,
    // but in this simple example, it's just for alignment.
    __shared__ float As[TILE_DIM][TILE_DIM + 1]; 
    __shared__ float Bs[TILE_DIM][TILE_DIM + 1]; 

    // Calculate the global row and column indices for the current thread in the output matrix C.
    int c_row_global = blockIdx.y * TILE_DIM + threadIdx.y; // Row index for C
    int c_col_global = blockIdx.x * TILE_DIM + threadIdx.x; // Column index for C

    // Accumulator for the C[c_row_global][c_col_global] element.
    // This will sum up contributions from multiple A and B tiles.
    float Cvalue = 0.0f;

    // Iterate over the K dimension (inner dimension) in steps of TILE_DIM.
    // Each step processes a TILE_DIM x TILE_DIM sub-block of A and B.
    // The loop runs `ceil(K / TILE_DIM)` times.
    for (int k_idx = 0; k_idx < K; k_idx += TILE_DIM) {
        // Load a tile from matrix A into shared memory As.
        // A is (M, K), and we need to transpose it.
        // So, As[threadIdx.y][threadIdx.x] corresponds to A[threadIdx.x][threadIdx.y + k_idx].
        // We add k_idx to the column index to move along the K dimension.
        // The condition checks if the current global index is within bounds of A.
        if (c_row_global < M && (threadIdx.x + k_idx) < K) {
            As[threadIdx.y][threadIdx.x] = A[(threadIdx.x + k_idx) * M + c_row_global]; // Transposed load
        } else {
            As[threadIdx.y][threadIdx.x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Load a tile from matrix B into shared memory Bs.
        // B is (K, N).
        // So, Bs[threadIdx.y][threadIdx.x] corresponds to B[(threadIdx.y + k_idx) * N + c_col_global].
        // We add k_idx to the row index to move along the K dimension.
        // The condition checks if the current global index is within bounds of B.
        if ((c_col_global < N) && ((threadIdx.y + k_idx) < K)) {
            Bs[threadIdx.y][threadIdx.x] = B[(threadIdx.y + k_idx) * N + c_col_global];
        } else {
            Bs[threadIdx.y][threadIdx.x] = 0.0f; // Pad with zeros if out of bounds
        }

        // Synchronize all threads in the block.
        // This ensures that both As and Bs tiles are fully loaded and available for all threads
        // before proceeding with computation using these tiles.
        __syncthreads();

        // Perform the dot product for the current tile.
        // Each thread calculates its contribution to Cvalue by summing products of elements
        // from the current As and Bs tiles.
        // As[threadIdx.y][i] accesses elements in the current row of As (which corresponds to a column of A).
        // Bs[i][threadIdx.x] accesses elements in the current column of Bs (which corresponds to a row of B).
        for (int i = 0; i < TILE_DIM; ++i) {
            Cvalue += As[threadIdx.y][i] * Bs[i][threadIdx.x];
        }

        // Synchronize all threads in the block again.
        // This synchronization is crucial to ensure that all threads have finished using the shared memory
        // tiles (As and Bs) for their current computation before the next iteration loads new tiles
        // into shared memory. Without this, data races could occur if a tile is overwritten before
        // all threads have finished reading from it.
        __syncthreads();
    }

    // Write the accumulated Cvalue to the global memory location corresponding to C[c_row_global][c_col_global].
    // The condition checks if the current global indices are within the bounds of the output matrix C.
    if (c_row_global < M && c_col_global < N) {
        C[c_row_global * N + c_col_global] = Cvalue;
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor matmul_transpose_a_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure inputs are on the correct device (HIP/CUDA) and are contiguous.
    // Contiguity simplifies indexing in the kernel.
    A = A.contiguous().to(A.device());
    B = B.contiguous().to(B.device());

    // Get dimensions from the input tensors.
    // A is (K, M) but we treat it as (M, K) due to transposition.
    // B is (K, N).
    int M = A.size(1); // Original M dimension of A
    int K = A.size(0); // Original K dimension of A
    int N = B.size(1); // N dimension of B

    // Validate input tensor dimensions.
    // A.T has shape (M, K), so A must be (K, M).
    // B must be (K, N) for matrix multiplication to be valid.
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor.");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor.");
    TORCH_CHECK(A.size(0) == B.size(0), "Matrix dimensions mismatch for multiplication: A.T (M, K) and B (K, N).");
    TORCH_CHECK(A.is_cuda(), "A must be on a CUDA/HIP device.");
    TORCH_CHECK(B.is_cuda(), "B must be on a CUDA/HIP device.");
    TORCH_CHECK(A.is_floating_point(), "A must be a floating-point tensor.");
    TORCH_CHECK(B.is_floating_point(), "B must be a floating-point tensor.");
    TORCH_CHECK(A.dtype() == torch::kFloat32, "A must be float32.");
    TORCH_CHECK(B.dtype() == torch::kFloat32, "B must be float32.");

    // Create the output tensor C with the correct shape (M, N).
    // It will be allocated on the same device as A and B.
    auto C = torch::empty({M, N}, A.options());

    // Get raw pointers to the tensor data.
    const float* A_ptr = A.data_ptr<float>();
    const float* B_ptr = B.data_ptr<float>();
    float* C_ptr = C.data_ptr<float>();

    // Define tile dimensions for the kernel launch.
    // TILE_DIM = 32 (as defined in the kernel).
    const int TILE_DIM = 32;

    // Calculate grid and block dimensions for hipLaunchKernelGGL.
    // Each thread block computes a TILE_DIM x TILE_DIM tile of the output matrix C.
    // Grid dimensions (gridDim.x, gridDim.y):
    // - gridDim.x: Number of blocks along the N dimension (columns of C).
    // - gridDim.y: Number of blocks along the M dimension (rows of C).
    dim3 grid_dim((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM);
    // Block dimensions (blockDim.x, blockDim.y):
    // - blockDim.x: TILE_DIM threads for columns within a block.
    // - blockDim.y: TILE_DIM threads for rows within a block.
    dim3 block_dim(TILE_DIM, TILE_DIM);

    // Launch the HIP kernel.
    hipLaunchKernelGGL(matmul_transpose_a_kernel,
                       grid_dim, block_dim, 0, 0, // 0 for shared_mem_bytes, 0 for default stream
                       A_ptr, B_ptr, C_ptr, M, K, N);

    // Check for any HIP errors after kernel launch.
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP kernel launch failed: %s\\n", hipGetErrorString(err));
        exit(EXIT_FAILURE); // Exit the program if a HIP error occurs.
    }

    return C;
}
"""

matmul_transpose_a = load_inline(
    name="matmul_transpose_a",
    cpp_sources=matmul_transpose_a_cpp_source,
    functions=["matmul_transpose_a_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_transpose_a = matmul_transpose_a

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.matmul_transpose_a.matmul_transpose_a_hip(A, B)