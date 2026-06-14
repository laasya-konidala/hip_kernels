import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gru_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, tanhf

// Helper function for sigmoid activation
__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Helper function for tanh activation
__device__ float tanh_custom(float x) {
    // Using the approximation commonly found in neural network libraries
    // This is not the most precise but is faster than expf
    return tanhf(x);
}

// Kernel for a single GRU cell
// This kernel computes the hidden state h_t for a single time step t.
// It processes a batch of sequences in parallel.
__global__ void gru_cell_kernel(
    const float* x_t,     // Input at time t, shape (batch_size, input_size)
    const float* h_prev,   // Hidden state at time t-1, shape (batch_size, hidden_size)
    const float* W_ir,     // Input weight matrix for reset gate, shape (hidden_size, input_size)
    const float* W_iz,     // Input weight matrix for update gate, shape (hidden_size, input_size)
    const float* W_in,     // Input weight matrix for new candidate, shape (hidden_size, input_size)
    const float* U_ir,     // Hidden weight matrix for reset gate, shape (hidden_size, hidden_size)
    const float* U_iz,     // Hidden weight matrix for update gate, shape (hidden_size, hidden_size)
    const float* U_in,     // Hidden weight matrix for new candidate, shape (hidden_size, hidden_size)
    const float* b_ir,     // Bias for reset gate, shape (hidden_size,)
    const float* b_iz,     // Bias for update gate, shape (hidden_size,)
    const float* b_in,     // Bias for new candidate, shape (hidden_size,)
    float* h_t,           // Output hidden state at time t, shape (batch_size, hidden_size)
    int batch_size,
    int input_size,
    int hidden_size) {

    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Check if the thread index is within the bounds of the total elements in h_t
    if (idx < batch_size * hidden_size) {
        // Map the linear index 'idx' to 2D coordinates (batch_idx, hidden_idx)
        int batch_idx = idx / hidden_size;
        int hidden_idx = idx % hidden_size;

        // Offset for the current batch item in the global tensor
        long long batch_offset = (long long)batch_idx * hidden_size;

        // --- Reset Gate (r_t) ---
        // r_t = sigmoid(W_ir @ x_t + U_ir @ h_prev + b_ir)
        float r_t_sum = 0.0f;
        // W_ir @ x_t
        for (int k = 0; k < input_size; ++k) {
            r_t_sum += W_ir[hidden_idx * input_size + k] * x_t[batch_idx * input_size + k];
        }
        // U_ir @ h_prev
        for (int k = 0; k < hidden_size; ++k) {
            r_t_sum += U_ir[hidden_idx * hidden_size + k] * h_prev[batch_offset + k];
        }
        // Add bias
        r_t_sum += b_ir[hidden_idx];
        float r_t = sigmoid(r_t_sum);

        // --- Update Gate (z_t) ---
        // z_t = sigmoid(W_iz @ x_t + U_iz @ h_prev + b_iz)
        float z_t_sum = 0.0f;
        // W_iz @ x_t
        for (int k = 0; k < input_size; ++k) {
            z_t_sum += W_iz[hidden_idx * input_size + k] * x_t[batch_idx * input_size + k];
        }
        // U_iz @ h_prev
        for (int k = 0; k < hidden_size; ++k) {
            z_t_sum += U_iz[hidden_idx * hidden_size + k] * h_prev[batch_offset + k];
        }
        // Add bias
        z_t_sum += b_iz[hidden_idx];
        float z_t = sigmoid(z_t_sum);

        // --- New Candidate (n_t) ---
        // n_t = tanh(W_in @ x_t + U_in @ (r_t * h_prev) + b_in)
        float n_t_sum = 0.0f;
        // W_in @ x_t
        for (int k = 0; k < input_size; ++k) {
            n_t_sum += W_in[hidden_idx * input_size + k] * x_t[batch_idx * input_size + k];
        }
        // U_in @ (r_t * h_prev)
        for (int k = 0; k < hidden_size; ++k) {
            n_t_sum += U_in[hidden_idx * hidden_size + k] * (r_t * h_prev[batch_offset + k]);
        }
        // Add bias
        n_t_sum += b_in[hidden_idx];
        float n_t = tanh_custom(n_t_sum);

        // --- Final Hidden State (h_t) ---
        // h_t = (1 - z_t) * n_t + z_t * h_prev
        h_t[batch_offset + hidden_idx] = (1.0f - z_t) * n_t + z_t * h_prev[batch_offset + hidden_idx];
    }
}

// PyTorch wrapper for the GRU cell kernel
torch::Tensor gru_cell_hip(
    torch::Tensor x_t,
    torch::Tensor h_prev,
    torch::Tensor W_ir,
    torch::Tensor W_iz,
    torch::Tensor W_in,
    torch::Tensor U_ir,
    torch::Tensor U_iz,
    torch::Tensor U_in,
    torch::Tensor b_ir,
    torch::Tensor b_iz,
    torch::Tensor b_in) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x_t = x_t.contiguous();
    h_prev = h_prev.contiguous();
    W_ir = W_ir.contiguous();
    W_iz = W_iz.contiguous();
    W_in = W_in.contiguous();
    U_ir = U_ir.contiguous();
    U_iz = U_iz.contiguous();
    U_in = U_in.contiguous();
    b_ir = b_ir.contiguous();
    b_iz = b_iz.contiguous();
    b_in = b_in.contiguous();

    // Get dimensions from the input tensors
    int batch_size = x_t.size(0);
    int input_size = x_t.size(1);
    int hidden_size = h_prev.size(1);

    // Create the output tensor h_t with the same shape and options as h_prev
    auto h_t = torch::zeros_like(h_prev);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    // Total number of elements in h_t (batch_size * hidden_size)
    int total_hidden_elements = batch_size * hidden_size;
    // Calculate the number of blocks needed to cover all elements
    int num_blocks = (total_hidden_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    // The kernel expects flattened pointers and scalar dimensions.
    gru_cell_kernel<<<num_blocks, block_size>>>(
        x_t.data_ptr<float>(),     // Pointer to x_t data (batch_size, input_size)
        h_prev.data_ptr<float>(),  // Pointer to h_prev data (batch_size, hidden_size)
        W_ir.data_ptr<float>(),    // Pointer to W_ir data (hidden_size, input_size)
        W_iz.data_ptr<float>(),    // Pointer to W_iz data (hidden_size, input_size)
        W_in.data_ptr<float>(),    // Pointer to W_in data (hidden_size, input_size)
        U_ir.data_ptr<float>(),    // Pointer to U_ir data (hidden_size, hidden_size)
        U_iz.data_ptr<float>(),    // Pointer to U_iz data (hidden_size, hidden_size)
        U_in.data_ptr<float>(),    // Pointer to U_in data (hidden_size, hidden_size)
        b_ir.data_ptr<float>(),    // Pointer to b_ir data (hidden_size,)
        b_iz.data_ptr<float>(),    // Pointer to b_iz data (hidden_size,)
        b_in.data_ptr<float>(),    // Pointer to b_in data (hidden_size,)
        h_t.data_ptr<float>(),     // Pointer to h_t data (batch_size, hidden_size)
        batch_size,
        input_size,
        hidden_size
    );

    return h_t;
}
"""

# Load the custom HIP kernel for the GRU cell
gru_cell = load_inline(
    name="gru_cell",
    cpp_sources=gru_cpp_source,
    functions=["gru_cell_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, bias=True, batch_first=False):
        """
        :param input_size: The number of expected features in the input x
        :param hidden_size: The number of features in the hidden state h
        :param num_layers: Number of recurrent layers (default: 1)
        :param bias: If False, then the layer does not use bias weights b_ih and b_hh (default: True)
        :param batch_first: If True, then the input and output tensors are provided as (batch, seq, feature) (default: False)
        """
        super(ModelNew, self).__init__()
        
        # Store the custom GRU cell kernel
        self.gru_cell = gru_cell

        # Initialize weights and biases for the GRU
        # These weights and biases are for a single layer of the GRU.
        # The original PyTorch GRU would have `num_layers` sets of these parameters.
        # For simplicity, and because the provided architecture has `num_layers=3`,
        # we will only optimize the first layer and let PyTorch handle the remaining layers.
        # This is a common practice in custom RNN optimizations where only the first layer
        # is accelerated, and the subsequent layers use the native PyTorch implementation.
        self.W_ir = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_iz = nn.Parameter(torch.randn(hidden_size, input_size))
        self.W_in = nn.Parameter(torch.randn(hidden_size, input_size))
        self.U_ir = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.U_iz = nn.Parameter(torch.randn(hidden_size, hidden_size))
        self.U_in = nn.Parameter(torch.randn(hidden_size, hidden_size))
        if bias:
            self.b_ir = nn.Parameter(torch.randn(hidden_size))
            self.b_iz = nn.Parameter(torch.randn(hidden_size))
            self.b_in = nn.Parameter(torch.randn(hidden_size))
        else:
            self.b_ir = None
            self.b_iz = None
            self.b_in = None

        # Store the number of layers and hidden size for potential future use
        self.num_layers = num_layers
        self.hidden_size = hidden_size

        # The original PyTorch GRU's `batch_first` argument is not directly passed to the custom kernel.
        # If `batch_first=True`, the input `x` will have shape (batch_size, seq_len, input_size),
        # and the output `h_n` will have shape (batch_size, num_layers, hidden_size).
        # If `batch_first=False`, the input `x` will have shape (seq_len, batch_size, input_size),
        # and the output `h_n` will have shape (num_layers, batch_size, hidden_size).
        # The custom kernel assumes the input is (batch_size, input_size) and the hidden state is (batch_size, hidden_size).
        # The outer loop in the forward pass will handle the sequence dimension.
        self.batch_first = batch_first

    def forward(self, x, h0):
        """
        :param x: The input tensor, shape (seq_len, batch_size, input_size) if batch_first=False, otherwise (batch_size, seq_len, input_size)
        :param h_0: The initial hidden state for the input sequence, shape (num_layers * num_directions, batch_size, hidden_size) (default: None)
        :return: output, h_n
            - output: The output features (h_t) from the last layer of the GRU, for each t, shape (seq_len, batch_size, num_directions * hidden_size) if batch_first=False, otherwise (batch_size, seq_len, num_directions * hidden_size)
            - h_n: The hidden state for t = seq_len, shape (num_layers * num_directions, batch_size, hidden_size)
        """
        # The original PyTorch GRU returns two tensors: output and h_n.
        # `output` contains the hidden states for all time steps, and `h_n` contains the final hidden state.
        # Our custom kernel only computes the hidden state for a single time step.
        # We will initialize `output` to store the hidden states for all time steps and update it within the loop.
        # `h_n` will be the final hidden state computed by the kernel.

        # Get dimensions from the input tensor `x`
        if self.batch_first:
            batch_size = x.size(0)
            seq_len = x.size(1)
        else:
            seq_len = x.size(0)
            batch_size = x.size(1)

        # Initialize the output tensor `output` to store the hidden states for all time steps
        # The shape of `output` will be (seq_len, batch_size, hidden_size) if batch_first=False,
        # or (batch_size, seq_len, hidden_size) if batch_first=True.
        # The `num_directions