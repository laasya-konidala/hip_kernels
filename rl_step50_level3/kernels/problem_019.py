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
    // The kernel expects pointers to float data.
    linear_relu_kernel<<<grid_size, block_size>>>(
        x.data_ptr<float>(),     // Pointer to input data
        w.data_ptr<float>(),    // Pointer to weight data
        b.data_ptr<float>(),    // Pointer to bias data
        out.data_ptr<float>(),    // Pointer to output data
        M, K, N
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
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        """
        MobileNetV1 architecture implementation.

        :param num_classes: The number of output classes (default: 1000)
        :param input_channels: The number of input channels (default: 3 for RGB images)
        :param alpha: Width multiplier (default: 1.0)
        """
        super(ModelNew, self).__init__()
        
        # Store the fused Linear + ReLU module
        self.fused_linear_relu = fused_linear_relu

        def conv_bn(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True)
            )
        
        def conv_dw(inp, oup, stride):
            return nn.Sequential(
                nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
                nn.BatchNorm2d(inp),
                nn.ReLU(inplace=True),
                
                nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
                nn.ReLU(inplace=True),
            )
        
        self.model = nn.Sequential(
            conv_bn(input_channels, int(32 * alpha), 2),
            conv_dw(int(32 * alpha), int(64 * alpha), 1),
            conv_dw(int(64 * alpha), int(128 * alpha), 2),
            conv_dw(int(128 * alpha), int(128 * alpha), 1),
            conv_dw(int(128 * alpha), int(256 * alpha), 2),
            conv_dw(int(256 * alpha), int(256 * alpha), 1),
            conv_dw(int(256 * alpha), int(512 * alpha), 2),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(1024 * alpha), 2),
            conv_dw(int(1024 * alpha), int(1024 * alpha), 1),
            nn.AvgPool2d(7),
        )
        
        # The final fully connected layer (fc) will be replaced with our custom Linear + ReLU fusion
        # Store the original fc layer's weight and bias for use in the custom kernel
        self.fc_weight = nn.Parameter(torch.randn(num_classes, int(1024 * alpha)))
        self.fc_bias = nn.Parameter(torch.randn(num_classes))
        
    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, input_channels, height, width)
        :return: The output tensor, shape (batch_size, num_classes)
        """
        x = self.model(x)
        x = x.view(x.size(0), -1) # Flatten the tensor from (N, C, 1, 1) to (N, C)
        
        # Call the fused Linear + ReLU kernel for the final layer
        # The output of the previous layer is x, which has shape (batch_size, int(1024 * alpha))
        # The weights are stored in self.fc_weight, shape (num_classes, int(1024 * alpha))
        # The biases are stored in self.fc_bias, shape (num_classes)
        x = self.fused_linear_relu.linear_relu_hip(x, self.fc_weight, self.fc_bias)
        
        return x

# Test code
batch_size = 10
input_channels = 3
height = 224
width = 224
num_classes = 1000
alpha = 1.0

def get_inputs():
    return [torch.rand(batch_size, input_channels, height, width)]

def get_init_inputs():
    return [num_classes, input_channels, alpha]