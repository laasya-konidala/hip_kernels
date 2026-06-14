import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_min_subtract_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For -FLT_MAX

__global__ void matmul_min_subtract_kernel(const float* a, const float* b, float* out, int M, int K, int N, float constant) {
    // Block index
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Thread index within the block
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Global row and column for the current element
    int globalRow = blockRow * blockDim.y + threadRow;
    int globalCol = blockCol * blockDim.x + threadCol;

    // Check bounds to ensure we are within the matrix dimensions
    if (globalRow < M && globalCol < N) {
        // Shared memory for tiles of A and B
        // TILE_DIM should be a multiple of 32 for optimal performance on AMD GPUs
        // and should be less than or equal to the block dimensions.
        // For a 256x256 block, TILE_DIM=32 is a good choice.
        const int TILE_DIM = 32; 
        __shared__ float sh_A[TILE_DIM][TILE_DIM];
        __shared__ float sh_B[TILE_DIM][TILE_DIM];

        // Accumulator for the C element
        float Cvalue = 0.0f;

        // Iterate over the K dimension (inner dimension) in steps of TILE_DIM
        for (int k_idx = 0; k_idx < K; k_idx += TILE_DIM) {
            // Calculate global indices for loading A and B
            // A: M x K matrix
            // B: K x N matrix
            int a_global_idx = globalRow * K + (k_idx + threadCol);
            int b_global_idx = (k_idx + threadRow) * N + globalCol;

            // Load a tile from A into shared memory (sh_A)
            // Load a tile from B into shared memory (sh_B)
            // Each thread loads one element from global memory A and B.
            if (a_global_idx < M * K) {
                sh_A[threadRow][threadCol] = a[a_global_idx];
            } else {
                sh_A[threadRow][threadCol] = 0.0f; // Pad with zeros if out of bounds
            }
            if (b_global_idx < K * N) {
                sh_B[threadRow][threadCol] = b[b_global_idx];
            } else {
                sh_B[threadRow][threadCol] = 0.0f; // Pad with zeros if out of bounds
            }

            // Synchronize all threads in the block to ensure shared memory is fully populated
            // before any thread starts computation using it.
            __syncthreads();

            // Perform the dot product for the current tile
            // Each thread computes its contribution to Cvalue by summing TILE_DIM products.
            for (int t = 0; t < TILE_DIM; ++t) {
                Cvalue += sh_A[threadRow][t] * sh_B[t][threadCol];
            }

            // Synchronize all threads in the block before the next iteration
            // to ensure all computations for the current tile are complete
            // and shared memory is ready for the next tile.
            __syncthreads();
        }

        // Apply min and subtract constant
        // The original PyTorch sequence was: x = torch.min(x, constant); x = x - constant;
        // This translates to: if Cvalue > constant, Cvalue = constant; Cvalue = Cvalue - constant;
        if (Cvalue > constant) {
            Cvalue = constant;
        }
        Cvalue = Cvalue - constant;

        // Store the final result in global memory
        out[globalRow * N + globalCol] = Cvalue;
    }
}

torch::Tensor matmul_min_subtract_hip(torch::Tensor a, torch::Tensor b, float constant) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    a = a.contiguous();
    b = b.contiguous();

    // Get dimensions from the input tensors
    int M = a.size(0); // Rows of A
    int K = a.size(1); // Columns of A, also rows of B (inner dimension)
    int N = b.size(1); // Columns of B

    // Create the output tensor on the same device and with the same data type as input 'a'
    auto out = torch::zeros({M, N}, a.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization.
    dim3 block_dim(32, 32); 
    dim3 grid_dim(
        (N + block_dim.x - 1) / block_dim.x, // Number of blocks in X-direction (columns)
        (M + block_dim.y - 1) / block_dim.y  // Number of blocks in Y-direction (rows)
    );

    // Launch the HIP kernel
    matmul_min_subtract_kernel<<<grid_dim, block_dim>>>(
        a.data_ptr<float>(),     // Pointer to matrix A data
        b.data_ptr<float>(),    // Pointer to matrix B data
        out.data_ptr<float>(),    // Pointer to output matrix data
        M, K, N,                // Dimensions passed to the kernel
        constant               // Constant value for min and subtract
    );

    return out;
}
"""

matmul_min_subtract = load_inline(
    name="matmul_min_subtract",
    cpp_sources=matmul_min_subtract_cpp_source,
    functions=["matmul_min_subtract_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, constant):
        super().__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(in_features, out_features).cuda()
        # Store the constant. Note: self.constant was a nn.Parameter in the original,
        # but it's not being updated and is only used as a scalar, so a regular float tensor is fine.
        self.constant = nn.Parameter(torch.tensor(constant)).cuda()
        # Store a reference to the custom HIP operation
        self.matmul_min_subtract_op = matmul_min_subtract

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication: x = self.linear(x)
        # 2. Minimum with constant: x = torch.min(x, self.constant)
        # 3. Subtract constant: x = x - self.constant
        # These three operations are fused into a single custom HIP kernel.
        x = self.matmul_min_subtract_op.matmul_min_subtract_hip(x, self.linear.weight, self.constant.item())
        
        return x