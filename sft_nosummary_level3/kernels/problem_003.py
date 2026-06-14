import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source for fused Linear + ReLU
fused_linear_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

// Kernel for fused matrix multiplication (X @ W.T) + Bias + ReLU
// This kernel computes: Out[m, n] = ReLU(sum_k(X[m, k] * W[n, k]) + B[n])
// X: Input tensor, dimensions (M, K)
// W: Weight tensor, dimensions (N, K) - PyTorch's nn.Linear stores weights as (out_features, in_features)
// B: Bias tensor, dimensions (N)
// Out: Output tensor, dimensions (M, N)
__global__ void fused_linear_relu_kernel(const float* x_ptr, const float* w_ptr, const float* b_ptr, float* out_ptr,
                                         int M, int K, int N) {
    // M = batch_size
    // K = input_features
    // N = output_features

    int m = blockIdx.y * blockDim.y + threadIdx.y; // Row index for output (batch_size)
    int n = blockIdx.x * blockDim.x + threadIdx.x; // Column index for output (output_features)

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

        // Apply ReLU activation: max(0, sum)
        out_ptr[m * N + n] = fmaxf(0.0f, sum);
    }
}

// C++ wrapper function to launch the HIP kernel
torch::Tensor fused_linear_relu_hip(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    w = w.contiguous();
    b = b.contiguous();

    // Get dimensions from the input tensors
    int M = x.size(0); // batch_size
    int K = x.size(1); // input_features
    int N = w.size(0); // output_features (number of output features for the linear layer)

    // Create the output tensor on the same device and with the same data type as input 'x'
    auto out = torch::zeros({M, N}, x.options());

    // Define block and grid dimensions for kernel launch
    const int TILE_DIM_X = 32; // Threads per block in X dimension
    const int TILE_DIM_Y = 32; // Threads per block in Y dimension

    dim3 block_dim(TILE_DIM_X, TILE_DIM_Y);
    dim3 grid_dim((N + TILE_DIM_X - 1) / TILE_DIM_X, (M + TILE_DIM_Y - 1) / TILE_DIM_Y);

    // Launch the HIP kernel
    hipLaunchKernelGGL(fused_linear_relu_kernel,
                       grid_dim,
                       block_dim,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       x.data_ptr<float>(),
                       w.data_ptr<float>(),
                       b.data_ptr<float>(),
                       out.data_ptr<float>(),
                       M, K, N);

    return out;
}
"""

# Load the inline HIP extension
fused_linear_relu = load_inline(
    name="fused_linear_relu",
    cpp_sources=fused_linear_relu_cpp_source,
    functions=["fused_linear_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        super(ModelNew, self).__init__()
        
        # Store the custom fused operation loaded from the HIP kernel
        self.fused_linear_relu_op = fused_linear_relu

        # ModuleList to hold the nn.Linear layers for the hidden layers
        # These layers will be fused with ReLU using our custom kernel
        self.linear_layers = nn.ModuleList()
        current_input_size = input_size
        
        for hidden_size in hidden_layer_sizes:
            # Create a standard nn.Linear layer. Its weights and biases will be used by the kernel.
            self.linear_layers.append(nn.Linear(current_input_size, hidden_size))
            current_input_size = hidden_size
        
        # The final layer is a standard nn.Linear without a subsequent ReLU activation
        self.final_linear = nn.Linear(current_input_size, output_size)

    def forward(self, x):
        # Iterate through the hidden layers, applying the fused Linear + ReLU operation
        for linear_layer in self.linear_layers:
            # The weights and biases of the nn.Linear layer are automatically moved to the GPU
            # when the ModelNew instance is moved (e.g., model.to('cuda')).
            # We pass these parameters directly to our custom HIP function.
            x = self.fused_linear_relu_op.fused_linear_relu_hip(x, linear_layer.weight, linear_layer.bias)
        
        # Apply the final linear layer using PyTorch's native implementation
        # This layer does not have a ReLU fused with it in the original architecture
        x = self.final_linear(x)
        return x