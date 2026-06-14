import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

vanilla_rnn_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For tanhf

// Kernel for element-wise Tanh activation
__global__ void tanh_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = tanhf(input[idx]);
    }
}

// Kernel for element-wise Linear transformation (fully connected layer)
// This kernel computes: output[idx] = dot(input_row, weight_matrix_row) + bias[idx]
// It's a simplified version for a single row of input and weight matrix.
__global__ void linear_kernel(const float* input, const float* weight, const float* bias, float* output, int batch_size, int input_size, int output_size) {
    int batch_idx = blockIdx.x; // Each block handles one batch item
    if (batch_idx < batch_size) {
        // Calculate the starting index for the current batch item in the input and output
        long long input_batch_offset = (long long)batch_idx * input_size;
        long long output_batch_offset = (long long)batch_idx * output_size;

        // Each thread computes one element of the output for the current batch item.
        int output_idx = threadIdx.x;
        if (output_idx < output_size) {
            float sum = 0.0f;
            // Compute dot product for output[output_idx]
            // This computes the weighted sum of inputs for the 'output_idx'-th output neuron.
            for (int k = 0; k < input_size; ++k) {
                sum += input[input_batch_offset + k] * weight[(long long)output_idx * input_size + k];
            }
            // Add bias (if provided, it's assumed to be broadcastable)
            sum += bias[output_idx];
            output[output_batch_offset + output_idx] = sum;
        }
    }
}

// C++ wrapper for the Tanh kernel
torch::Tensor tanh_hip(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    tanh_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);
    return output;
}

// C++ wrapper for the Linear kernel
torch::Tensor linear_hip(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(weight.is_floating_point(), "Weight tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    // Ensure dimensions match for matrix multiplication: (N, M) x (M, K)
    // Input: (batch_size, input_size)
    // Weight: (output_size, input_size)
    // Bias: (output_size)
    int batch_size = input.size(0);
    int input_size = input.size(1);
    int output_size = weight.size(0);

    TORCH_CHECK(input_size == weight.size(1), "Input size must match weight's input size for multiplication");
    TORCH_CHECK(output_size == bias.size(0), "Output size must match bias size");

    auto output = torch::empty({batch_size, output_size}, input.options());

    const int block_size = 256;
    const int num_blocks = batch_size; // Each block handles one batch item

    linear_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        input_size,
        output_size
    );
    return output;
}
"""

# Load the custom HIP kernels
vanilla_rnn_kernels = load_inline(
    name="vanilla_rnn_kernels",
    cpp_sources=vanilla_rnn_cpp_source,
    functions=["tanh_hip", "linear_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initialize the Vanilla RNN model.

        :param input_size: The number of input features (int).
        :param hidden_size: The size of the hidden state (int).
        :param output_size: The number of output features (int).
        """
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.hidden = torch.randn((batch_size, hidden_size))
        
        # Store the loaded custom kernels
        self.tanh_op = vanilla_rnn_kernels.tanh_hip
        self.linear_op = vanilla_rnn_kernels.linear_hip
        
        # Define the RNN cell components (input to hidden, hidden to hidden, and hidden to output)
        # These are nn.Linear layers, but we'll use our custom kernel for their forward pass.
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)  # Input to hidden
        self.h2o = nn.Linear(hidden_size, output_size)  # Hidden to output
        self.tanh_module = nn.Tanh()  # Activation function for hidden state (we'll use custom for i2h, this for h2o)

    def forward(self, x: torch.Tensor, initial_hidden=None) -> torch.Tensor:
        """
        Forward pass of the Vanilla RNN.

        :param x: Input tensor of shape (batch_size, input_size).
        :param hidden: Hidden state tensor of shape (batch_size, hidden_size).
        :return: Output tensor of shape (batch_size, output_size), and the new hidden state.
        """
        if initial_hidden is not None:
            self.hidden.copy_(initial_hidden)
        self.hidden = self.hidden.to(x.device)
        
        # 1. Concatenate input and hidden state
        combined = torch.cat((x, self.hidden), dim=1)  # Output shape (batch_size, input_size + hidden_size)
        
        # 2. Update hidden state using custom linear and tanh kernels
        # The weights and biases for i2h are stored in self.i2h.weight and self.i2h.bias
        self.hidden = self.linear_op(combined, self.i2h.weight, self.i2h.bias)
        self.hidden = self.tanh_op(self.hidden)
        
        # 3. Compute output using PyTorch's nn.Linear (which uses cuBLAS on GPU) and custom tanh
        # The weights and biases for h2o are stored in self.h2o.weight and self.h2o.bias
        output = self.linear_op(self.hidden, self.h2o.weight, self.h2o.bias)
        output = self.tanh_module(output) # Using PyTorch's Tanh for output activation
        
        return output

batch_size = 256
input_size = 16384
hidden_size = 16384
output_size = 8192
sequence_length = 256

def get_inputs():
    return [torch.rand(batch_size, input_size),torch.rand(batch_size, hidden_size)]

def get_init_inputs():
    return [input_size, hidden_size, output_size]