import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused GEMM, bias addition, and ReLU activation
fused_gemm_bias_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

// Kernel for fused matrix multiplication (X @ W.T) + Bias + ReLU
// This kernel computes: Out[m, n] = ReLU(sum_k(X[m, k] * W[n, k]) + Bias[n])
// X: Input tensor, dimensions (M, K)
// W: Weight tensor, dimensions (N, K) - PyTorch's nn.Linear stores weights as (out_features, in_features)
// Bias: Bias tensor, dimensions (N)
// Out: Output tensor, dimensions (M, N)
__global__ void fused_gemm_bias_relu_kernel(const float* x_ptr, const float* w_ptr, const float* bias_ptr, float* out_ptr,
                                           int M, int K, int N) {
    // M = batch_size
    // K = in_features
    // N = out_features

    // Calculate global thread ID in a 2D grid
    int m = blockIdx.y * blockDim.y + threadIdx.y; // Row index for output (batch_size)
    int n = blockIdx.x * blockDim.x + threadIdx.x; // Column index for output (out_features)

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
        sum += bias_ptr[n];

        // Apply ReLU activation: max(0, sum)
        out_ptr[m * N + n] = (sum > 0.0f) ? sum : 0.0f;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_gemm_bias_relu_hip(torch::Tensor x, torch::Tensor w, torch::Tensor bias) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    w = w.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    int M = x.size(0); // batch_size
    int K = x.size(1); // in_features
    int N = w.size(0); // out_features (number of output features for the linear layer)

    // Create the output tensor on the same device and with the same data type as input 'x'
    auto out = torch::zeros({M, N}, x.options());

    // Define block and grid dimensions for kernel launch
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover all elements (M rows, N columns)
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, // Grid X for N columns
                    (M + block_size.y - 1) / block_size.y ); // Grid Y for M rows

    // Launch the HIP kernel
    // The kernel expects row-major (C-style) indexing, which is the default for PyTorch tensors.
    fused_gemm_bias_relu_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),     // Pointer to input data X (batch_size, in_features)
        w.data_ptr<float>(),      // Pointer to weight data W (out_features, in_features)
        bias.data_ptr<float>(),    // Pointer to bias data Bias (out_features)
        out.data_ptr<float>(),    // Pointer to output data Out (batch_size, out_features)
        M, K, N                   // Dimensions passed to the kernel
    );

    return out;
}
"""

# Load the HIP kernel and its PyTorch wrapper function
fused_gemm_bias_relu = load_inline(
    name="fused_gemm_bias_relu",
    cpp_sources=fused_gemm_bias_relu_cpp_source,
    functions=["fused_gemm_bias_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features, bias=False).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_gemm_bias_relu

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Call the fused HIP kernel for GEMM, bias addition, and ReLU activation
        # The weights (self.gemm.weight) and bias (self.bias) are parameters of the model.
        # The input 'x' is the current batch of data.
        return self.fused_op.fused_gemm_bias_relu_hip(x, self.gemm.weight, self.bias)