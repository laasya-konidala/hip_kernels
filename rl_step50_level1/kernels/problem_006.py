import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_large_k_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For floorf

// TILE_DIM defines the size of the square tile processed by each thread block.
// A common choice for performance is 16 or 32. Larger tiles might increase
// shared memory usage but reduce global memory accesses per element.
#define TILE_DIM 16

__global__ void matmul_large_k_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block index in the C matrix (output of matmul)
    int blockRowC = blockIdx.y;
    int blockColC = blockIdx.x;

    // Thread index within the block
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Global row and column of C that this thread is responsible for computing
    int globalRowC = blockRowC * TILE_DIM + threadRow;
    int globalColC = blockColC * TILE_DIM + threadCol;

    // Accumulator for the C element this thread is responsible for
    float Cvalue = 0.0f;

    // Shared memory for tiles of A and B
    // These tiles are loaded from global memory and reused by all threads in the block.
    __shared__ float As[TILE_DIM][TILE_DIM];
    __shared__ float Bs[TILE_DIM][TILE_DIM];

    // Iterate over the K dimension (inner dimension) in steps of TILE_DIM
    // Each step processes a TILE_DIM x TILE_DIM sub-block to compute a partial sum
    // for the Cvalue this thread is responsible for.
    for (int k_idx = 0; k_idx < K; k_idx += TILE_DIM) {
        // Load a tile from matrix A into shared memory (As)
        // Each thread loads one element.
        // A's element at (globalRowC, k_idx + threadCol) goes into As[threadRow][threadCol]
        if (globalRowC < M && (k_idx + threadCol) < K) {
            As[threadRow][threadCol] = A[globalRowC * K + (k_idx + threadCol)];
        } else {
            // Pad with zeros if out of bounds to avoid reading invalid memory
            // and ensure correctness of multiplication (0 * anything = 0).
            As[threadRow][threadCol] = 0.0f;
        }

        // Load a tile from matrix B into shared memory (Bs)
        // Each thread loads one element.
        // B's element at (k_idx + threadRow, globalColC) goes into Bs[threadRow][threadCol]
        if ((k_idx + threadRow) < K && globalColC < N) {
            Bs[threadRow][threadCol] = B[(k_idx + threadRow) * N + globalColC];
        } else {
            // Pad with zeros if out of bounds
            Bs[threadRow][threadCol] = 0.0f;
        }

        // Synchronize all threads in the block to ensure both tiles are fully loaded
        // before any thread starts using them for computation.
        __syncthreads();

        // Perform the dot product for the current tile
        // Each thread computes its contribution to Cvalue by summing TILE_DIM products.
        for (int t = 0; t < TILE_DIM; ++t) {
            Cvalue += As[threadRow][t] * Bs[t][threadCol];
        }

        // Synchronize all threads in the block before the next iteration
        // to ensure all computations for the current tiles are complete
        // and shared memory is ready for the next tile loads.
        __syncthreads();
    }

    // Write the accumulated Cvalue to the global memory location for C[globalRowC][globalColC]
    if (globalRowC < M && globalColC < N) {
        C[globalRowC * N + globalColC] = Cvalue;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor matmul_large_k_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    A = A.contiguous().cuda();
    B = B.contiguous().cuda();

    // Get dimensions from the input tensors
    int M = A.size(0); // Rows of A
    int K = A.size(1); // Columns of A, Rows of B (inner dimension)
    int N = B.size(1); // Columns of B

    // Create the output tensor C with shape (M, N) and move it to the CUDA device
    auto C = torch::zeros({M, N}, A.options()).cuda();

    // Define block and grid dimensions for the kernel launch
    // Each block processes a TILE_DIM x TILE_DIM portion of the output C matrix.
    dim3 block_dim(TILE_DIM, TILE_DIM);
    dim3 grid_dim(
        (N + TILE_DIM - 1) / TILE_DIM, // Number of blocks in X-direction (columns of C)
        (M + TILE_DIM - 1) / TILE_DIM  // Number of blocks in Y-direction (rows of C)
    );

    // Launch the HIP kernel
    // The arguments are: kernel function, grid dimensions, block dimensions, shared memory bytes (0 for static),
    // stream (hipStream_t(0) for default), and kernel arguments.
    hipLaunchKernelGGL(matmul_large_k_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory bytes (0 for static shared memory)
                       hipStream_t(0), // default stream
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N);

    return C;
}
"""

matmul_large_k = load_inline(
    name="matmul_large_k",
    cpp_sources=matmul_large_k_cpp_source,
    functions=["matmul_large_k_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.matmul_large_k = matmul_large_k

    def forward(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return self.matmul_large_k.matmul_large_k_hip(A, B)