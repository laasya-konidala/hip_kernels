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
    def __init__(self, input_size, layer_sizes, output_size):
        """
        :param input_size: The number of input features
        :param layer_sizes: A list of ints containing the sizes of each hidden layer
        :param output_size: The number of output features
        """
        super(ModelNew, self).__init__()
        
        # Store the custom fused operation loaded from the inline extension
        self.fused_linear_relu_op = fused_linear_relu

        # ModuleList to hold the final linear layer and any additional layers if needed
        # This is initialized with a single nn.Linear layer by default
        self.final_layers = nn.ModuleList([nn.Linear(layer_sizes[-1], output_size)])
        
        # Counter for the number of fused Linear+ReLU layers
        self.num_fused_layers = 0
        
        # Iterate through the layer_sizes to create fused Linear+ReLU layers
        # and any remaining nn.Linear layers if the list length is odd
        for i in range(0, len(layer_sizes) - 1, 2):
            # For each pair of layers, create a fused Linear+ReLU kernel
            # The weights and biases for these layers are combined into a single kernel launch
            in_features = layer_sizes[i]
            out_features = layer_sizes[i + 1]
            
            # Create a nn.Linear layer for the current pair. Its weights and biases will be used
            # by the custom HIP kernel for the Linear+ReLU operation.
            linear_layer = nn.Linear(in_features, out_features)
            
            # Store the nn.Linear layer in the ModuleList. Its parameters will be optimized
            # by PyTorch's standard optimizers during training.
            self.final_layers.append(linear_layer)
            
            # Increment the count of fused layers
            self.num_fused_layers += 1
        
        # If there's an odd number of layers, the last layer won't be fused and remains a standard nn.Linear
        if len(layer_sizes) % 2 != 0:
            # The last layer size is the second-to-last element in layer_sizes
            # The output size for this layer is the final output_size provided to the Model
            last_linear_in_features = layer_sizes[-2]
            self.final_layers.append(nn.Linear(last_linear_in_features, output_size))

    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        # Iterate through the layers, applying the custom fused kernel where applicable
        for i in range(self.num_fused_layers):
            # For each fused layer, get the weights and biases from the corresponding nn.Linear layer
            weights = self.final_layers[i].weight
            biases = self.final_layers[i].bias
            
            # Launch the custom HIP kernel for Linear+ReLU
            # The input 'x' is passed as-is for the first dimension (batch_size)
            x = self.fused_linear_relu_op.linear_relu_hip(x, weights, biases)
        
        # Apply any remaining standard nn.Linear layers (if the total number of layers was odd)
        # These layers are applied sequentially using PyTorch's native operations
        for layer in self.final_layers[self.num_fused_layers:]:
            x = layer(x)
        
        return x