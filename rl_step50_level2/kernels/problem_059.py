import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_swish_scaling_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf

__global__ void matmul_swish_scaling_kernel(const float* A, const float* B, float* C, int M, int K, int N, float scaling_factor) {
    // Block index
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Thread index within the block
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Global row and column index for the C matrix
    int C_row = blockRow * blockDim.y + threadRow;
    int C_col = blockCol * blockDim.x + threadCol;

    // Check bounds to ensure we are within the C matrix dimensions
    if (C_row < M && C_col < N) {
        // Shared memory for tiles of A and B
        // TILE_DIM should be a multiple of 32 for optimal performance on AMD GPUs
        // and should ideally be less than or equal to the block size (e.g., 16, 32, 64)
        // A tile: TILE_DIM x TILE_DIM
        // B tile: TILE_DIM x TILE_DIM
        const int TILE_DIM = 16; 
        __shared__ float sh_A[TILE_DIM][TILE_DIM];
        __shared__ float sh_B[TILE_DIM][TILE_DIM];

        // Accumulator for the C[C_row][C_col] element
        float C_value = 0.0f;

        // Number of tiles to process to compute C[C_row][C_col]
        int num_tiles = K / TILE_DIM;

        // Loop over the K dimension (inner dimension) in tiles
        for (int t = 0; t < num_tiles; ++t) {
            // Calculate global column index for A and global row index for B
            // for the current tile
            int A_global_col = t * TILE_DIM + threadCol;
            int B_global_row = t * TILE_DIM + threadRow;

            // Load a tile from matrix A into shared memory (sh_A)
            // A[C_row][A_global_col]
            if (C_row < M && A_global_col < K) {
                sh_A[threadRow][threadCol] = A[C_row * K + A_global_col];
            } else {
                // Pad with zeros if out of bounds (to avoid reading invalid memory)
                sh_A[threadRow][threadCol] = 0.0f;
            }

            // Load a tile from matrix B into shared memory (sh_B)
            // B[B_global_row][C_col]
            if (B_global_row < K && C_col < N) {
                sh_B[threadRow][threadCol] = B[B_global_row * N + C_col];
            } else {
                // Pad with zeros if out of bounds
                sh_B[threadRow][threadCol] = 0.0f;
            }

            // Synchronize all threads in the block to ensure both tiles are loaded
            // before any thread starts computation with them.
            __syncthreads();

            // Perform the dot product for the current tile
            // Each thread computes its contribution to C_value by summing TILE_DIM products.
            for (int k = 0; k < TILE_DIM; ++k) {
                C_value += sh_A[threadRow][k] * sh_B[k][threadCol];
            }

            // Synchronize all threads in the block before the next iteration
            // to ensure all computations for the current tile are complete
            // and shared memory is ready for the next tile.
            __syncthreads();
        }

        // Store the accumulated C_value in the global memory location C[C_row][C_col]
        if (C_row < M && C_col < N) {
            C[C_row * N + C_col] = C_value;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor matmul_swish_scaling_hip(torch::Tensor A, torch::Tensor B, float scaling_factor) {
    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0); // Rows of A
    int K = A.size(1); // Columns of A, also rows of B
    int N = B.size(1); // Columns of B

    // Create the output tensor C on the same device and with the same data type as A
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 16x16 threads (256 threads per block) is a common choice
    // for matrix multiplication kernels.
    dim3 block_dim(16, 16); 
    // Calculate grid dimensions to cover the entire C matrix
    dim3 grid_dim((N + block_dim.x - 1) / block_dim.x, (M + block_dim.y - 1) / block_dim.y);

    // Launch the HIP kernel
    matmul_swish_scaling_kernel<<<grid_dim, block_dim>>>(
        A.data_ptr<float>(),     // Pointer to matrix A data
        B.data_ptr<float>(),    // Pointer to matrix B data
        C.data_ptr<float>(),    // Pointer to matrix C data
        M, K, N,                // Dimensions passed to the kernel
        scaling_factor           // Scaling factor
    );

    // Apply Swish activation: x * sigmoid(x)
    // sigmoid(x) = 1 / (1 + exp(-x))
    // The Swish activation is element-wise, so we can apply it directly to the C tensor.
    // We will use a parallel kernel launch for this element-wise operation.
    __global__ void apply_swish_kernel(float* C_data, int total_elements) {
        // Calculate the global index for the current thread
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx < total_elements) {
            float x = C_data[idx];
            // Calculate sigmoid(x)
            float sigmoid_x = 1.0f / (1.0f + expf(-x));
            // Apply Swish activation: x * sigmoid(x)
            C_data[idx] = x * sigmoid_x;
        }
    }

    // Define block and grid dimensions for the Swish activation kernel launch
    const int swish_block_size = 256; // A common block size for element-wise kernels
    int total_elements = M * N;
    int num_swish_blocks = (total_elements + swish_block_size - 1) / swish_block_size;

    // Launch the Swish activation kernel
    apply_swish_kernel<<<num_swish_blocks, swish_block_size>>>(
        C.data_ptr<float>(),    // Pointer to matrix C data
        total_elements          // Total number of elements in C
    );

    // Apply scaling: C = C * scaling_factor
    // This is another element-wise operation, so we can use the same parallel kernel.
    __global__ void apply_scaling_kernel(float* C_data, int total_elements, float scaling_factor) {
        // Calculate the global index for the current thread
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx < total_elements) {
            C_data[idx] = C_data[idx] * scaling_factor;
        }
    }

    // Define block and grid dimensions for the scaling kernel launch (using the same as Swish)
    int num_scaling_blocks = (total_elements + swish_block_size - 1) / swish_block_size;

    // Launch the scaling kernel
    apply_scaling_kernel<<<num_scaling_blocks, swish_block_size>>>(
        C.data_ptr<float>(),    // Pointer to matrix C data
        total_elements,          // Total number of elements in C
        scaling_factor           // Scaling factor
    );

    return C;
}
"""

matmul_swish_scaling = load_inline(
    name="matmul_swish_scaling",
    cpp_sources=matmul_swish_scaling_cpp_source,
    functions=["matmul_swish_scaling_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        # Initialize the weight matrix for the linear layer
        # The weight matrix is of shape (out_features, in_features)
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.scaling_factor = scaling_factor
        self.matmul_swish_scaling = matmul_swish_scaling

    def forward(self, x):
        # Input x is of shape (batch_size, in_features)
        # Weight is of shape (out_features, in_features)
        # Bias is of shape (out_features)
        
        # Perform the matrix multiplication: x @ weight.T + bias
        # The weight matrix needs to be transposed for the correct dot product
        # PyTorch's nn.Linear typically stores weights as (out_features, in_features)
        # and expects an input of shape (batch_size, in_features).
        # The operation x @ weight.T is equivalent to torch.nn.functional.linear(x, weight, bias).
        # Output of this multiplication will be (batch_size, out_features).
        
        # Call the custom HIP kernel for matmul, Swish activation, and scaling
        # The weight matrix needs to be transposed for the kernel (as it expects A @ B)
        # So, we pass weight.t() which is (in_features, out_features).
        # The output of this kernel will be (batch_size, out_features).
        x = self.matmul_swish_scaling.matmul_swish_scaling_hip(x, self.weight.t(), self.scaling_factor)
        
        # Add bias (element-wise broadcast)
        # The bias tensor is of shape (out_features), and PyTorch automatically broadcasts
        # it to (batch_size, out_features) when adding.
        x = x + self.bias
        
        return x

batch_size = 128
in_features = 32768
out_features = 32768
scaling_factor = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor]