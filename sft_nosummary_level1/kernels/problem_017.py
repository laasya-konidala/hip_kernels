import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_transposed_b_cpp_source = """
#include <hip/hip_runtime.h>
#include <cstdio> // For printf in case of debugging, though generally avoid in kernels

__global__ void matmul_transposed_b_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block and thread indices
    int blockRow = blockIdx.y; // Row of the C-tile this block computes
    int blockCol = blockIdx.x; // Column of the C-tile this block computes

    // Thread indices within the block
    int threadRow = threadIdx.y; // Local row within the C-tile
    int threadCol = threadIdx.x; // Local column within the C-tile

    // Dimensions of the C-tile each block computes (e.g., 32x32)
    const int TILE_DIM = 32; 

    // Global row and column of C that this thread is responsible for
    int C_global_row = blockRow * TILE_DIM + threadRow;
    int C_global_col = blockCol * TILE_DIM + threadCol;

    // Accumulator for the C[C_global_row][C_global_col] element
    float Cvalue = 0.0f;

    // Shared memory for tiles of A and B
    // Using TILE_DIM + 1 for padding to potentially mitigate bank conflicts
    // __shared__ keyword places arrays in GPU's on-chip shared memory (LDS)
    __shared__ float sh_A[TILE_DIM][TILE_DIM + 1]; 
    __shared__ float sh_B[TILE_DIM][TILE_DIM + 1]; 

    // Loop over the K dimension (inner product dimension) to compute the C tile
    // Each iteration processes a TILE_DIM x TILE_DIM sub-matrix of A and B
    for (int k_idx = 0; k_idx < K; k_idx += TILE_DIM) {
        // Load a tile of matrix A into shared memory (sh_A)
        // Each thread loads one element from global memory A into shared memory sh_A
        // A[C_global_row][k_idx + threadCol] -> sh_A[threadRow][threadCol]
        if (C_global_row < M && (k_idx + threadCol) < K) {
            sh_A[threadRow][threadCol] = A[C_global_row * K + (k_idx + threadCol)];
        } else {
            // Pad with zeros if out of bounds, effectively ignoring contributions
            sh_A[threadRow][threadCol] = 0.0f; 
        }

        // Load a tile of matrix B (transposed) into shared memory (sh_B)
        // Each thread loads one element from global memory B into shared memory sh_B
        // B[k_idx + threadRow][C_global_col] -> sh_B[threadRow][threadCol]
        // Note: B is KxN, so B[k_idx + threadRow][C_global_col] translates to B[(k_idx + threadRow) * N + C_global_col]
        if ((k_idx + threadRow) < K && C_global_col < N) {
            sh_B[threadRow][threadCol] = B[(k_idx + threadRow) * N + C_global_col];
        } else {
            // Pad with zeros if out of bounds
            sh_B[threadRow][threadCol] = 0.0f; 
        }

        // Synchronize threads: ensure all threads in the block have loaded their data into shared memory
        // This is crucial for correct computation as threads depend on each other's shared data
        __syncthreads();

        // Perform the dot product for the current tile using shared memory
        // Each thread calculates its contribution to Cvalue by iterating through the TILE_DIM
        for (int t = 0; t < TILE_DIM; ++t) {
            Cvalue += sh_A[threadRow][t] * sh_B[t][threadCol];
        }

        // Synchronize threads: ensure all threads have finished their computation for the current tile
        // before moving to the next tile or writing results.
        __syncthreads();
    }

    // Write the final accumulated Cvalue to global memory C
    // Only write if the global indices are within the bounds of the output matrix C (MxN)
    if (C_global_row < M && C_global_col < N) {
        C[C_global_row * N + C_global_col] = Cvalue;
    }
}

torch::Tensor matmul_transposed_b_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout simplifies indexing in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0);
    int K = A.size(1);
    int N = B.size(0); // B is KxN, so its first dimension is N

    // Create the output tensor C with shape (M, N)
    auto C = torch::empty({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    const int TILE_DIM = 32; // Each block computes a TILE_DIM x TILE_DIM sub-matrix of C
    dim3 blockDim(TILE_DIM, TILE_DIM); // Threads per block (e.g., 32x32 = 1024 threads)
    dim3 gridDim((N + TILE_DIM - 1) / TILE_DIM, (M + TILE_DIM - 1) / TILE_DIM); // Number of blocks needed

    // Launch the HIP kernel
    hipLaunchKernelGGL(matmul_transposed_b_kernel,
                       gridDim,
                       blockDim,
                       0, // Amount of shared memory to allocate (0 for static shared memory)
                       0, // Stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N);

    // Check for any errors during kernel execution
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        fprintf(stderr, "HIP error in matmul_transposed_b_hip: %s\\n", hipGetErrorString(err));
        // In a production environment, you might want to throw a Python exception here.
    }

    return C;
}
"""

matmul_transposed_b = load_inline(
    name="matmul_transposed_b",
    cpp_sources=matmul_transposed_b_cpp_source,
    functions=["matmul_transposed_b_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_transposed_b = matmul_transposed_b

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.matmul_transposed_b.matmul_transposed_b_hip(A, B)