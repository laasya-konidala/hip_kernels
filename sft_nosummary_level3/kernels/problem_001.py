import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the fused Linear + ReLU kernel
fused_linear_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void fused_linear_relu_kernel(const float* input, const float* weight, const float* bias, float* output,
                                         int M, int K, int N) {
    // M = batch_size
    // K = input_features
    // N = output_features

    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (n_idx < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += input[k_idx] * weight[n_idx * K + k_idx];
        }
        
        if (bias != nullptr) {
            sum += bias[n_idx];
        }
        
        output[n_idx] = fmaxf(0.0f, sum); // ReLU activation
    }
}

torch::Tensor fused_linear_relu_hip(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    // Get dimensions
    int M = input.size(0); // batch_size
    int K = input.size(1); // input_features
    int N = weight.size(0); // output_features

    // Create output tensor
    auto output = torch::empty({M, N}, input.options());

    // Launch kernel
    const int block_size = 256;
    const int num_blocks = (N + block_size - 1) / block_size;

    hipLaunchKernelGGL(fused_linear_relu_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       0, // shared memory size
                       0, // stream
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       bias.defined() ? bias.data_ptr<float>() : nullptr,
                       output.data_ptr<float>(),
                       M, K, N);

    return output;
}
"""

fused_linear_relu = load_inline(
    name="fused_linear_relu",
    cpp_sources=fused_linear_relu_cpp_source,
    functions=["fused_linear_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, layer_sizes, output_size):
        super(ModelNew, self).__init__()
        
        # Store the custom fused operation
        self.fused_linear_relu_op = fused_linear_relu

        # Create the nn.Linear layers and move them to the GPU
        self.layers = nn.ModuleList()
        current_input_size = input_size
        
        for layer_size in layer_sizes:
            linear_layer = nn.Linear(current_input_size, layer_size).cuda()
            self.layers.append(linear_layer)
            current_input_size = layer_size
        
        self.final_linear = nn.Linear(current_input_size, output_size).cuda()

    def forward(self, x):
        x = x.cuda() # Ensure input is on GPU

        for layer in self.layers:
            # Each layer is a nn.Linear followed by ReLU
            # We replace it with our fused kernel
            x = self.fused_linear_relu_op.fused_linear_relu_hip(x, layer.weight, layer.bias)
        
        # The final layer is just a nn.Linear, no ReLU
        x = self.final_linear(x)
        
        return x