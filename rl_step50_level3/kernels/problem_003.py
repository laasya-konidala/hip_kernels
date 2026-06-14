import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused Linear + ReLU
fused_linear_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

// Kernel for fused matrix multiplication (X @ W.T) + Bias + ReLU
// This kernel computes: Out[m, n] = ReLU(sum_k(X[m, k] * W[n, k]) + B[n])
// X: Input tensor, dimensions (M, K)
// W: Weight tensor, dimensions (N, K) - PyTorch's nn.Linear stores weights as (out_features, in_features)
// B: Bias tensor, dimensions (N)
// Out: Output tensor, dimensions (M, N)
__global__ void linear_relu_kernel(const float* x_ptr, const float* w_ptr, const float* b_ptr, float* out_ptr,
                                   int M, int K, int N) {
    // M = batch_size
    // K = input_features
    // N = output_features

    // Calculate global thread ID in a 2D grid
    int m = blockIdx.y * blockDim.y + threadIdx.y; // Row index for output (batch_size)
    int n = blockIdx.x * blockDim.x + threadIdx.x; // Column index for output (output_features)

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

        // Apply ReLU activation: max(0, sum)
        out_ptr[m * N + n] = (sum > 0.0f) ? sum : 0.0f;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor linear_relu_hip(torch::Tensor x, torch::Tensor w, torch::Tensor b) {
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
    // Using a 2D block of 32x32 threads (1024 threads per block) is a common optimization
    dim3 block_size(32, 32); 
    // Calculate grid dimensions to cover all elements (M rows, N columns)
    dim3 grid_size( (N + block_size.x - 1) / block_size.x, // Grid X for N columns
                    (M + block_size.y - 1) / block_size.y ); // Grid Y for M rows

    // Launch the HIP kernel
    // The kernel expects pointers to float data, so we use data_ptr<float>()
    linear_relu_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),     // Pointer to input data
        w.data_ptr<float>(),    // Pointer to weight data
        b.data_ptr<float>(),    // Pointer to bias data
        out.data_ptr<float>(),    // Pointer to output data
        M, K, N                   // Dimensions passed to the kernel
    );

    return out;
}
"""

# Load the fused Linear + ReLU kernel
fused_linear_relu = load_inline(
    name="fused_linear_relu",
    cpp_sources=fused_linear_relu_cpp_source,
    functions=["linear_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_layer_sizes, output_size):
        """
        :param input_size: The number of input features
        :param hidden_layer_sizes: A list of ints containing the sizes of each hidden layer
        :param output_size: The number of output features
        """
        super(ModelNew, self).__init__()
        
        # Store the fused Linear + ReLU module
        self.fused_linear_relu = fused_linear_relu

        # ModuleList to hold the final linear layer and any additional layers if needed
        # In this case, it will only contain the final Linear layer as ReLU is fused
        self.final_layers = nn.ModuleList()

        # Initialize the first hidden layer using nn.Linear (not fused)
        # This is because the input to the network is not the output of a ReLU activation
        self.first_hidden_layer = nn.Linear(input_size, hidden_layer_sizes[0])
        self.first_hidden_layer.to('cuda') # Ensure this layer is on GPU

        # Initialize the subsequent hidden layers using the fused Linear + ReLU kernel
        current_input_size = hidden_layer_sizes[0]
        for hidden_size in hidden_layer_sizes[1:]:
            # The weights and biases for the linear part of the fused layer
            # are initialized here and passed to the HIP kernel.
            linear_layer = nn.Linear(current_input_size, hidden_size)
            linear_layer.to('cuda') # Ensure the linear layer is on GPU
            self.final_layers.append(linear_layer) # Store the nn.Linear layer for its parameters
            current_input_size = hidden_size

        # Initialize the final output layer using nn.Linear (not fused)
        self.final_output_layer = nn.Linear(current_input_size, output_size)
        self.final_output_layer.to('cuda') # Ensure this layer is on GPU

    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Pass the input through the first hidden layer (Linear + ReLU, not fused)
        x = self.first_hidden_layer(x)
        x = F.relu(x) # Apply ReLU activation separately for the first layer

        # Pass the output of the first layer through the subsequent hidden layers
        # These layers are fused Linear + ReLU
        for linear_layer in self.final_layers:
            # The weights and biases are part of the nn.Linear module stored in self.final_layers
            # We pass these parameters directly to the HIP kernel.
            x = self.fused_linear_relu.linear_relu_hip(x, linear_layer.weight, linear_layer.bias)

        # Pass the output of the final hidden layer through the final output layer (Linear, not fused)
        x = self.final_output_layer(x)
        
        return x

# Test code
batch_size = 1024
input_size = 8192
hidden_layer_sizes = [1024] * 16  # deep network with wider layers
output_size = 8192

def get_inputs():
    return [torch.rand(batch_size, input_size)]

def get_init_inputs():
    return [input_size, hidden_layer_sizes, output_size]