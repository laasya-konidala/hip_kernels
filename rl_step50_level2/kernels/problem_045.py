import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused Linear + Sigmoid
fused_linear_sigmoid_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, logf, fmaxf

// Device function for Sigmoid activation
__device__ float sigmoid_device(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Fused kernel for performing a matrix multiplication (X @ W.T) + Bias + Sigmoid
// This kernel computes: Out[m, n] = sigmoid(sum_k(X[m, k] * W[n, k]) + B[n])
// X: Input tensor, dimensions (M, K)
// W: Weight tensor, dimensions (N, K) - PyTorch's nn.Linear stores weights as (out_features, in_features)
// B: Bias tensor, dimensions (N)
// Out: Output tensor, dimensions (M, N)
__global__ void linear_sigmoid_kernel(const float* x_ptr, const float* w_ptr, const float* b_ptr, float* out_ptr,
                                   int M, int K, int N) {
    // M = batch_size
    // K = hidden_size
    // N = output_size

    // Calculate global thread ID in a 2D grid
    int m = blockIdx.y * blockDim.y + threadIdx.y; // Row index for output (batch_size)
    int n = blockIdx.x * blockDim.x + threadIdx.x; // Column index for output (output_size)

    // Check bounds to ensure thread is within the output matrix
    if (m < M && n < N) {
        float sum = 0.0f;
        // Perform dot product for output element (m, n)
        // This computes the (m, n) element of X @ W.T
        // where X is (M, K) and W.T is (K, N).
        // Since W is stored as (N, K), W.T[k, n] is W[n, k].
        for (int k = 0; k < K; ++k) {
            sum += x_ptr[m * K + k] * w_ptr[n * K + k]; // x[m][k] * w[n][k]
        }

        // Add bias (broadcasted across the batch dimension)
        sum += b_ptr[n];

        // Apply Sigmoid activation
        out_ptr[m * N + n] = sigmoid_device(sum);
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor linear_sigmoid_hip(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    w = w.contiguous();
    b = b.contiguous();

    // Get dimensions from the input tensors
    int M = x.size(0); // batch_size
    int K = x.size(1); // hidden_size
    int N = w.size(0); // output_size (number of output features for the linear layer)

    // Create the output tensor on the same device and with the same data type as input 'x'
    auto out = torch::zeros({M, N}, x.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover all elements (M rows, N columns)
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, // Grid X for N columns
                    (M + block_size.y - 1) / block_size.y ); // Grid Y for M rows

    // Launch the HIP kernel
    linear_sigmoid_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(), // Pointer to input data
        w.data_ptr<float>(), // Pointer to weight data
        b.data_ptr<float>(), // Pointer to bias data
        out.data_ptr<float>(), // Pointer to output data
        M, K, N
    );

    return out;
}
"""

# Load the fused Linear + Sigmoid kernel
fused_linear_sigmoid = load_inline(
    name="fused_linear_sigmoid",
    cpp_sources=fused_linear_sigmoid_cpp_source,
    functions=["linear_sigmoid_hip"],
    verbose=True,
)

# Define the HIP kernel for fused Linear + Softmax
fused_linear_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, logf, fmaxf

// Fused kernel for performing a matrix multiplication (X @ W.T) + Bias + Softmax
// This kernel computes: Out[m, n] = softmax(sum_k(X[m, k] * W[n, k]) + B[n])
// X: Input tensor, dimensions (M, K)
// W: Weight tensor, dimensions (N, K) - PyTorch's nn.Linear stores weights as (out_features, in_features)
// B: Bias tensor, dimensions (N)
// Out: Output tensor, dimensions (M, N)
__global__ void linear_softmax_kernel(const float* x_ptr, const float* w_ptr, const float* b_ptr, float* out_ptr,
                                   int M, int K, int N) {
    // M = batch_size
    // K = hidden_size
    // N = output_size

    // Calculate global thread ID in a 2D grid
    int m = blockIdx.y * blockDim.y + threadIdx.y; // Row index for output (batch_size)
    int n = blockIdx.x * blockDim.x + threadIdx.x; // Column index for output (output_size)

    // Check bounds to ensure thread is within the output matrix
    if (m < M && n < N) {
        float sum = 0.0f;
        // Perform dot product for output element (m, n)
        // This computes the (m, n) element of X @ W.T
        // where X is (M, K) and W.T is (K, N).
        // Since W is stored as (N, K), W.T[k, n] is W[n][k].
        for (int k = 0; k < K; ++k) {
            sum += x_ptr[m * K + k] * w_ptr[n * K + k]; // x[m][k] * w[n][k]
        }

        // Add bias (broadcasted across the batch dimension)
        sum += b_ptr[n];

        // Store the unnormalized value in shared memory for later use in softmax denominator
        extern __shared__ float s_data[];
        s_data[m * N + n] = sum;
    }
}

// PyTorch wrapper function that launches the HIP kernel for Linear + Softmax
torch::Tensor linear_softmax_hip(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    w = w.contiguous();
    b = b.contiguous();

    // Get dimensions from the input tensors
    int M = x.size(0); // batch_size
    int K = x.size(1); // hidden_size
    int N = w.size(0); // output_size (number of output features for the linear layer)

    // Create the output tensor on the same device and with the same data type as input 'x'
    auto out = torch::zeros({M, N}, x.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover all elements (M rows, N columns)
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, // Grid X for N columns
                    (M + block_size.y - 1) / block_size.y ); // Grid Y for M rows

    // Calculate shared memory size required for the linear kernel
    // It needs to store M * N floats
    size_t shared_mem_size_linear = M * N * sizeof(float);

    // Launch the HIP kernel for the linear part, storing results in shared memory
    linear_softmax_kernel<<<grid_size, block_size, shared_mem_size_linear>>>(
        x.data_ptr<float>(), // Pointer to input data
        w.data_ptr<float>(), // Pointer to weight data
        b.data_ptr<float>(), // Pointer to bias data
        out.data_ptr<float>(), // Pointer to output data (will be overwritten by softmax results)
        M, K, N
    );

    // Synchronize to ensure the linear kernel completes before softmax reduction
    // This is important because the softmax kernel reads from shared memory written by linear_softmax_kernel
    hipDeviceSynchronize();

    // Launch the HIP kernel for Softmax reduction along dimension 1 (columns)
    // This kernel expects the unnormalized values to be in shared memory
    // and will write the softmax probabilities to the output tensor.
    // The reduction is performed per row (batch element).
    softmax_reduction_kernel<<<M, 256>>>(
        out.data_ptr<float>(), // Pointer to output data (will store softmax results)
        shared_mem_size_linear, // Total size of shared memory (M * N floats)
        N // Number of columns (output features) for each row
    );

    return out;
}
"""

# Load the fused Linear + Softmax kernel
fused_linear_softmax = load_inline(
    name="fused_linear_softmax",
    cpp_sources=fused_linear_softmax_cpp_source,
    functions=["linear_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a fused Linear + Sigmoid, then another fused Linear + Softmax,
    and finally computes LogSumExp over features using PyTorch's optimized implementation.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        # Initialize the first linear layer and move it to the GPU
        self.linear1 = nn.Linear(input_size, hidden_size).cuda()
        # Initialize the second linear layer and move it to the GPU
        self.linear2 = nn.Linear(hidden_size, output_size).cuda()
        
        # Store references to the fused custom operations
        self.fused_linear_sigmoid_op = fused_linear_sigmoid
        self.fused_linear_softmax_op = fused_linear_softmax

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. First Linear + Sigmoid
        # The weights and biases of the first linear layer are automatically moved to the GPU
        # when the ModelNew instance is created (due to .cuda()).
        x = self.fused_linear_sigmoid_op.linear_sigmoid_hip(x, self.linear1.weight, self.linear1.bias)

        # 2. Second Linear + Softmax
        # The weights and biases of the second linear layer are automatically moved to the GPU
        # when the ModelNew instance is created (due to .cuda()).
        x = self.fused_linear_softmax_op.linear_softmax_hip(x, self.linear2.weight, self.linear2.bias)

        # 3. LogSumExp (using PyTorch's optimized implementation)
        # This operation is typically handled by PyTorch's optimized backend
        # and is not fused with the custom kernels for this example.
        # x = torch.logsumexp(x, dim=1)  # compute LogSumExp over features per sample
        # For the purpose of this optimization, we keep the PyTorch call as is.
        # If further fusion with a custom kernel for LogSumExp is desired, it would be implemented similarly.
        x = torch.logsumexp(x, dim=1)  # compute LogSumExp over features per sample
        
        return x