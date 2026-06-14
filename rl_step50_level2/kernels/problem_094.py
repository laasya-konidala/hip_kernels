import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyPyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# GEMM kernel
gemm_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void gemm_kernel(const float* A, const float* B, float* C, int M, int K, int N) {
    // Block index
    int blockRow = blockIdx.y;
    int blockCol = blockIdx.x;

    // Thread index within the block
    int threadRow = threadIdx.y;
    int threadCol = threadIdx.x;

    // Global row and column index for the C matrix element this thread will compute
    int C_global_row = blockRow * blockDim.y + threadRow;
    int C_global_col = blockCol * blockDim.x + threadCol;

    // Accumulator for the C[C_global_row][C_global_col] element
    float Cvalue = 0.0f;

    // Each thread computes one element of the C matrix.
    // C[C_global_row][C_global_col] = sum_k (A[C_global_row][k] * B[k][C_global_col])
    if (C_global_row < M && C_global_col < N) {
        for (int k = 0; k < K; ++k) {
            // A is M x K, B is K x N
            // A[C_global_row][k] is A[C_global_row * K + k]
            // B[k][C_global_col] is B[k * N + C_global_col]
            Cvalue += A[C_global_row * K + k] * B[k * N + C_global_col];
        }
        C[C_global_row * N + C_global_col] = Cvalue;
    }
}

torch::Tensor gemm_hip(torch::Tensor A, torch::Tensor B) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    A = A.contiguous();
    B = B.contiguous();

    // Get dimensions from the input tensors
    int M = A.size(0); // rows of A
    int K = A.size(1); // cols of A, rows of B
    int N = B.size(1); // cols of B

    // Create the output tensor C with shape (M, N)
    auto C = torch::zeros({M, N}, A.options());

    // Define block and grid dimensions for kernel launch
    // Using a 16x16 thread block is a common choice for matrix multiplication
    const int BLOCK_SIZE_X = 16; // Threads per block in X dimension
    const int BLOCK_SIZE_Y = 16; // Threads per block in Y dimension

    dim3 block_dim(BLOCK_SIZE_X, BLOCK_SIZE_Y);
    dim3 grid_dim(
        (N + BLOCK_SIZE_X - 1) / BLOCK_SIZE_X, // Number of blocks in X direction (for N columns)
        (M + BLOCK_SIZE_Y - 1) / BLOCK_SIZE_Y  // Number of blocks in Y direction (for M rows)
    );

    // Launch the HIP kernel
    hipLaunchKernelGGL(gemm_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       A.data_ptr<float>(),
                       B.data_ptr<float>(),
                       C.data_ptr<float>(),
                       M, K, N);

    return C;
}
"""

# BiasAdd kernel
bias_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void bias_add_kernel(const float* input, const float* bias, float* output, int M, int N) {
    // Each thread processes one element of the output tensor.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < M * N) {
        // Calculate the row index
        int row = idx / N;

        // Perform: output[row][col] = input[row][col] + bias[col]
        // The bias tensor is 1D with size N, so we index it with col (idx % N).
        output[idx] = input[idx] + bias[idx % N];
    }
}

torch::Tensor bias_add_hip(torch::Tensor input, torch::Tensor bias) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    int M = input.size(0); // rows
    int N = input.size(1); // columns

    // Create the output tensor with the same shape and options as the input
    auto output = torch::zeros_like(input);

    // Define block and grid dimensions for kernel launch
    const int BLOCK_SIZE = 256; // A common block size for element-wise operations
    int total_elements = M * N;
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Launch the HIP kernel
    hipLaunchKernelGGL(bias_add_kernel,
                       num_blocks,
                       BLOCK_SIZE,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       bias.data_ptr<float>(),
                       output.data_ptr<float>(),
                       M, N);

    return output;
}
"""

# Hardtanh kernel
hardtanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void hardtanh_kernel(const float* input, float* output, float min_val, float max_val, int total_elements) {
    // Each thread processes one element of the output tensor.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        float val = input[idx];
        // Hardtanh: max(min_val, min(max_val, val))
        output[idx] = (val < min_val) ? min_val : ((val > max_val) ? max_val : val);
    }
}

torch::Tensor hardtanh_hip(torch::Tensor input, float min_val, float max_val) {
    // Ensure the input tensor is on the device and is contiguous
    input = input.contiguous();

    // Get the total number of elements in the input tensor
    int total_elements = input.numel();

    // Create the output tensor with the same shape and options as the input
    auto output = torch::zeros_like(input);

    // Define block and grid dimensions for kernel launch
    const int BLOCK_SIZE = 256; // A common block size for element-wise operations
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Launch the HIP kernel
    hipLaunchKernelGGL(hardtanh_kernel,
                       num_blocks,
                       BLOCK_SIZE,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       min_val,
                       max_val,
                       total_elements);

    return output;
}
"""

# Mish kernel
mish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, logf, tanhf

__global__ void mish_kernel(const float* input, float* output, int total_elements) {
    // Each thread processes one element of the output tensor.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        float x = input[idx];
        // Mish: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x))
        
        // Calculate softplus(x)
        float softplus_x = logf(1.0f + expf(x));
        
        // Calculate Mish(x)
        output[idx] = x * tanhf(softplus_x);
    }
}

torch::Tensor mish_hip(torch::Tensor input) {
    // Ensure the input tensor is on the device and is contiguous
    input = input.contiguous();

    // Get the total number of elements in the input tensor
    int total_elements = input.numel();

    // Create the output tensor with the same shape and options as the input
    auto output = torch::zeros_like(input);

    // Define block and grid dimensions for kernel launch
    const int BLOCK_SIZE = 256; // A common block size for element-wise operations
    int num_blocks = (total_elements + BLOCK_SIZE - 1) / BLOCK_SIZE;

    // Launch the HIP kernel
    hipLaunchKernelGGL(mish_kernel,
                       num_blocks,
                       BLOCK_SIZE,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       output.data_ptr<float>(),
                       total_elements);

    return output;
}
"""

# Load the custom HIP kernels
gemm = load_inline(
    name="gemm",
    cpp_sources=gemm_cpp_source,
    functions=["gemm_hip"],
    verbose=True,
)

bias_add = load_inline(
    name="bias_add",
    cpp_sources=bias_add_cpp_source,
    functions=["bias_add_hip"],
    verbose=True,
)

hardtanh = load_inline(
    name="hardtanh",
    cpp_sources=hardtanh_cpp_source,
    functions=["hardtanh_hip"],
    verbose=True,
)

mish = load_inline(
    name="mish",
    cpp_sources=mish_cpp_source,
    functions=["mish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM, BiasAdd, Hardtanh, Mish, and GroupNorm operations in sequence
    using custom HIP kernels for GEMM, BiasAdd, Hardtanh, and Mish.
    """
    def __init__(self, in_features, out_features, bias_shape, num_groups):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm_weight = nn.Parameter(torch.randn(out_features, in_features)).cuda()
        self.gemm_bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.hardtanh_min = 0.0 # Hardcoded min value for Hardtanh
        self.hardtanh_max = 1.0 # Hardcoded max value for Hardtanh
        self.groupnorm = nn.GroupNorm(num_groups=num_groups, num_channels=out_features).cuda()

        # Store references to the loaded custom HIP kernels
        self.gemm_kernel = gemm
        self.bias_add_kernel = bias_add
        self.hardtanh_kernel = hardtanh
        self.mish_kernel = mish

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_features).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, out_features).
        """
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. GEMM: x = x @ self.gemm_weight.T
        # The nn.Linear's weight is stored as (out_features, in_features),
        # so we need to transpose it to perform a matrix multiplication
        # with the input x (batch_size, in_features).
        # The result will be (batch_size, out_features).
        x = self.gemm_kernel.gemm_hip(x, self.gemm_weight.T)

        # 2. BiasAdd: x = x + self.gemm_bias
        x = self.bias_add_kernel.bias_add_hip(x, self.gemm_bias)

        # 3. Hardtanh: x = hardtanh(x, min_val=0.0, max_val=1.0)
        x = self.hardtanh_kernel.hardtanh_hip(x, self.hardtanh_min, self.hardtanh_max)

        # 4. Mish: x = mish(x)
        x = self.mish_kernel.mish_hip(x)

        # 5. GroupNorm: x = groupnorm(x)
        x = self.groupnorm(x)
        
        return x