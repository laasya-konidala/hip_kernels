import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_sigmoid_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf

__global__ void matmul_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // M = batch_size, K = hidden_size, N = 1
    // Each block computes one element of the output matrix C
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y; // Row index for C
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x; // Column index for C

    // Check bounds
    if (m_idx < M && n_idx < N) {
        float sum = 0.0f;
        // Each thread computes a partial sum for C[m_idx][n_idx]
        for (int k = 0; k < K; ++k) {
            sum += A[m_idx * K + k] * B[k * N + n_idx];
        }
        C[m_idx * N + n_idx] = sum;
    }
}

__global__ void sigmoid_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Sigmoid function: 1 / (1 + exp(-x))
        out[idx] = 1.0f / (1.0f + expf(-x[idx]));
    }
}

__global__ void sum_rows_kernel(const float* x, float* out, int M, int K) {
    // M = batch_size, K = hidden_size
    // Each block computes the sum of one row (batch element)
    int m_idx = blockIdx.x * blockDim.x + threadIdx.x; // Batch index

    // Check bounds
    if (m_idx < M) {
        float thread_partial_sum = 0.0f;
        // Each thread computes a partial sum for the current row
        for (int k = 0; k < K; ++k) {
            thread_partial_sum += x[m_idx * K + k];
        }
        // Use shared memory for reduction within the block
        extern __shared__ float s_data[];
        s_data[threadIdx.x] = thread_partial_sum;
        __syncthreads();

        // Perform parallel reduction in shared memory
        // This assumes blockDim.x is a power of 2 for optimal performance
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Only the first thread in the block writes the final sum to global memory
        if (threadIdx.x == 0) {
            out[m_idx] = s_data[0];
        }
    }
}

torch::Tensor matmul_sigmoid_sum_hip(torch::Tensor A, torch::Tensor B) {
    // A: (M, K)
    // B: (K, N)
    // C: (M, N)
    int M = A.size(0); // batch_size
    int K = A.size(1); // hidden_size
    int N = B.size(1); // 1

    // 1. Matrix multiplication (A * B)
    // Output C will have shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for the matmul kernel
    // Each block computes one element of the output matrix C
    dim3 block_size(1, 1); // Each block computes one element (M, N)
    dim3 grid_size(N, M);  // Grid covers all elements (N columns, M rows)

    matmul_kernel<<<grid_size, block_size>>>(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M, K, N
    );

    // 2. Sigmoid activation on the result of matmul
    // Sigmoid is applied element-wise, so we can use a 1D kernel
    int total_elements_C = M * N;
    auto sigmoid_C = torch::zeros_like(C);

    const int sigmoid_block_size = 256;
    const int sigmoid_num_blocks = (total_elements_C + sigmoid_block_size - 1) / sigmoid_block_size;

    sigmoid_kernel<<<sigmoid_num_blocks, sigmoid_block_size>>>(
        C.data_ptr<float>(),
        sigmoid_C.data_ptr<float>(),
        total_elements_C
    );

    // 3. Sum along dimension 1 (columns) of the sigmoid output
    // The sum_rows_kernel expects a 2D tensor (M, K) and produces a 1D tensor (M)
    // Since N=1, sigmoid_C is effectively (M, 1), and we sum along the 1 dimension.
    auto sum_result = torch::zeros({M}, A.options());

    const int sum_block_size = 256; // Threads per block for row reduction
    const int sum_num_blocks = M;   // One block per row

    // Calculate shared memory size required for reduction
    // It needs to be sum_block_size * sizeof(float)
    size_t shared_mem_bytes = sum_block_size * sizeof(float);

    sum_rows_kernel<<<sum_num_blocks, sum_block_size, shared_mem_bytes>>>(
        sigmoid_C.data_ptr<float>(),
        sum_result.data_ptr<float>(),
        M, 1 // K=1 because we're summing a (M, 1) tensor
    );

    return sum_result.view({M, 1}); // Ensure the final output is (M, 1)
}
"""

matmul_sigmoid_sum = load_inline(
    name="matmul_sigmoid_sum",
    cpp_sources=matmul_sigmoid_sum_cpp_source,
    functions=["matmul_sigmoid_sum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.linear = nn.Linear(input_size, hidden_size).cuda()
        self.matmul_sigmoid_sum = matmul_sigmoid_sum

    def forward(self, x):
        # x: (batch_size, input_size)
        # Perform the linear transformation
        # Output of linear: (batch_size, hidden_size)
        x = self.linear(x)

        # Create a (hidden_size, 1) tensor of ones for the second matmul argument
        # This is effectively a sum along the hidden_size dimension
        ones_tensor = torch.ones(x.size(1), 1).cuda()

        # Call the custom HIP kernel for matmul, sigmoid, and sum
        # The output of this kernel will be (batch_size, 1)
        x = self.matmul_sigmoid_sum.matmul_sigmoid_sum_hip(x, ones_tensor)
        
        return x

batch_size = 128
input_size = 32768
hidden_size = 32768

def get_inputs():
    return [torch.rand(batch_size, input_size).cuda()]

def get_init_inputs():
    return [input_size, hidden_size]