import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

lstm_custom_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf

// Helper function for sigmoid activation
__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Helper function for tanh activation
__device__ float tanhf_custom(float x) {
    // Using the approximation commonly found in neural network libraries
    // This is not the most precise but is fast and sufficient for many applications.
    // For x > 4, tanhf(x) is very close to 1.0.
    // For x < -4, tanhf(x) is very close to -1.0.
    // The approximation below is good for a wider range and is often used in practice.
    const float k = 1.0f / (1.0f + expf(-2.0f * x));
    return 2.0f * k - 1.0f;
}

// Kernel for a single LSTM cell
// This kernel computes the output, hidden, and cell states for a single LSTM cell
// for a batch of sequences at a given time step.
__global__ void lstm_cell_kernel(
    const float* x_t,          // Input data at time step t, shape (batch_size, input_size)
    const float* h_prev,        // Hidden state at previous time step, shape (batch_size, hidden_size)
    const float* c_prev,        // Cell state at previous time step, shape (batch_size, hidden_size)
    const float* w_ih,          // Input-hidden weight matrix, shape (4*hidden_size, input_size)
    const float* w_hh,          // Hidden-hidden weight matrix, shape (4*hidden_size, hidden_size)
    const float* b_ih,          // Input-hidden bias, shape (4*hidden_size)
    const float* b_hh,          // Hidden-hidden bias, shape (4*hidden_size)
    float* h_out,               // Output hidden state, shape (batch_size, hidden_size)
    float* c_out,               // Output cell state, shape (batch_size, hidden_size)
    int batch_size,
    int input_size,
    int hidden_size) {

    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the hidden state
    int total_hidden_elements = batch_size * hidden_size;

    if (idx < total_hidden_elements) {
        // Determine the batch index and hidden unit index for the current element
        int batch_idx = idx / hidden_size;
        int hidden_unit_idx = idx % hidden_size;

        // Offset for the current batch item in the global batch dimension
        int batch_offset = batch_idx * hidden_size;

        // Initialize accumulators for the four gates (input, forget, cell, output)
        // and the candidate cell state.
        float gate_i_acc = 0.0f;
        float gate_f_acc = 0.0f;
        float gate_c_acc = 0.0f;
        float gate_o_acc = 0.0f;

        // --- Input Gate (i_t) ---
        // i_t = sigmoid(W_{ii} * x_t + b_{ii} + W_{hi} * h_{t-1} + b_{hi})
        // Input-hidden contribution (W_{ii} * x_t)
        for (int k = 0; k < input_size; ++k) {
            gate_i_acc += w_ih[hidden_unit_idx * input_size + k] * x_t[batch_idx * input_size + k];
        }
        // Input-hidden bias (b_{ii})
        gate_i_acc += b_ih[hidden_unit_idx];
        
        // Hidden-hidden contribution (W_{hi} * h_{t-1})
        for (int k = 0; k < hidden_size; ++k) {
            gate_i_acc += w_hh[hidden_unit_idx * hidden_size + k] * h_prev[batch_offset + k];
        }
        // Hidden-hidden bias (b_{hi})
        gate_i_acc += b_hh[hidden_unit_idx];
        
        // Apply sigmoid activation
        float gate_i = sigmoid(gate_i_acc);

        // --- Forget Gate (f_t) ---
        // f_t = sigmoid(W_{if} * x_t + b_{if} + W_{hf} * h_{t-1} + b_{hf})
        // Input-hidden contribution (W_{if} * x_t)
        for (int k = 0; k < input_size; ++k) {
            gate_f_acc += w_ih[(hidden_size + hidden_unit_idx) * input_size + k] * x_t[batch_idx * input_size + k];
        }
        // Input-hidden bias (b_{if})
        gate_f_acc += b_ih[hidden_size + hidden_unit_idx];
        
        // Hidden-hidden contribution (W_{hf} * h_{t-1})
        for (int k = 0; k < hidden_size; ++k) {
            gate_f_acc += w_hh[(hidden_size + hidden_unit_idx) * hidden_size + k] * h_prev[batch_offset + k];
        }
        // Hidden-hidden bias (b_{hf})
        gate_f_acc += b_hh[hidden_size + hidden_unit_idx];
        
        // Apply sigmoid activation
        float gate_f = sigmoid(gate_f_acc);

        // --- Cell Gate (c_t) ---
        // c_t = tanh(W_{ig} * x_t + b_{ig} + W_{hg} * h_{t-1} + b_{hg})
        // Input-hidden contribution (W_{ig} * x_t)
        for (int k = 0; k < input_size; ++k) {
            gate_c_acc += w_ih[(2 * hidden_size + hidden_unit_idx) * input_size + k] * x_t[batch_idx * input_size + k];
        }
        // Input-hidden bias (b_{ig})
        gate_c_acc += b_ih[2 * hidden_size + hidden_unit_idx];
        
        // Hidden-hidden contribution (W_{hg} * h_{t-1})
        for (int k = 0; k < hidden_size; ++k) {
            gate_c_acc += w_hh[(2 * hidden_size + hidden_unit_idx) * hidden_size + k] * h_prev[batch_offset + k];
        }
        // Hidden-hidden bias (b_{hg})
        gate_c_acc += b_hh[2 * hidden_size + hidden_unit_idx];
        
        // Apply tanh activation
        float gate_c = tanhf_custom(gate_c_acc);

        // --- Output Gate (o_t) ---
        // o_t = sigmoid(W_{io} * x_t + b_{io} + W_{ho} * h_{t-1} + b_{ho})
        // Input-hidden contribution (W_{io} * x_t)
        for (int k = 0; k < input_size; ++k) {
            gate_o_acc += w_ih[(3 * hidden_size + hidden_unit_idx) * input_size + k] * x_t[batch_idx * input_size + k];
        }
        // Input-hidden bias (b_{io})
        gate_o_acc += b_ih[3 * hidden_size + hidden_unit_idx];
        
        // Hidden-hidden contribution (W_{ho} * h_{t-1})
        for (int k = 0; k < hidden_size; ++k) {
            gate_o_acc += w_hh[(3 * hidden_size + hidden_unit_idx) * hidden_size + k] * h_prev[batch_offset + k];
        }
        // Hidden-hidden bias (b_{ho})
        gate_o_acc += b_hh[3 * hidden_size + hidden_unit_idx];
        
        // Apply sigmoid activation
        float gate_o = sigmoid(gate_o_acc);

        // --- Update Cell State (c_t) ---
        // c_t = f_t * c_{t-1} + i_t * c_t
        float c_new = gate_f * c_prev[batch_offset + hidden_unit_idx] + gate_i * gate_c;
        c_out[batch_offset + hidden_unit_idx] = c_new;

        // --- Update Hidden State (h_t) ---
        // h_t = o_t * tanh(c_t)
        float h_new = gate_o * tanhf_custom(c_new);
        h_out[batch_offset + hidden_unit_idx] = h_new;
    }
}

// PyTorch wrapper for the LSTM cell kernel
torch::Tensor lstm_cell_hip(
    torch::Tensor x_t,
    torch::Tensor h_prev,
    torch::Tensor c_prev,
    torch::Tensor w_ih,
    torch::Tensor w_hh,
    torch::Tensor b_ih,
    torch::Tensor b_hh) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x_t = x_t.contiguous();
    h_prev = h_prev.contiguous();
    c_prev = c_prev.contiguous();
    w_ih = w_ih.contiguous();
    w_hh = w_hh.contiguous();
    b_ih = b_ih.contiguous();
    b_hh = b_hh.contiguous();

    // Get dimensions from the input tensors
    int batch_size = x_t.size(0);
    int input_size = x_t.size(1);
    int hidden_size = h_prev.size(1);

    // Create output tensors for hidden and cell states
    auto h_out = torch::zeros_like(h_prev);
    auto c_out = torch::zeros_like(c_prev);

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    int total_hidden_elements = batch_size * hidden_size;
    int num_blocks = (total_hidden_elements + block_size - 1) / block_size;

    // Launch the LSTM cell kernel
    lstm_cell_kernel<<<num_blocks, block_size>>>(
        x_t.data_ptr<float>(),     // Input data at time step t
        h_prev.data_ptr<float>(),    // Hidden state at previous time step
        c_prev.data_ptr<float>(),    // Cell state at previous time step
        w_ih.data_ptr<float>(),      // Input-hidden weight matrix
        w_hh.data_ptr<float>(),      // Hidden-hidden weight matrix
        b_ih.data_ptr<float>(),      // Input-hidden bias
        b_hh.data_ptr<float>(),      // Hidden-hidden bias
        h_out.data_ptr<float>(),    // Output hidden state
        c_out.data_ptr<float>(),    // Output cell state
        batch_size,
        input_size,
        hidden_size);

    return h_out;
}
"""

lstm_custom = load_inline(
    name="lstm_custom",
    cpp_sources=lstm_custom_cpp_source,
    functions=["lstm_cell_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        """
        Initialize the LSTM model.

        :param input_size: The number of expected features in the input `x`
        :param hidden_size: The number of features in the hidden state `h`
        :param num_layers: Number of recurrent layers
        :param output_size: The number of output features
        :param dropout: If non-zero, introduces a Dropout layer on the outputs of each LSTM layer except the last layer
        """
        super(ModelNew, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lstm_custom = lstm_custom

        # Initialize weights and biases for the custom LSTM kernel
        # These weights and biases are typically learned during training.
        # For this custom kernel, we need to ensure they are on the GPU.
        self.w_ih = nn.Parameter(torch.randn(4 * hidden_size, input_size)).cuda()
        self.w_hh = nn.Parameter(torch.randn(4 * hidden_size, hidden_size)).cuda()
        self.b_ih = nn.Parameter(torch.randn(4 * hidden_size)).cuda()
        self.b_hh = nn.Parameter(torch.randn(4 * hidden_size)).cuda()

        # Fully connected layer for the final output
        self.fc = nn.Linear(hidden_size, output_size).cuda()

    def forward(self, x, h0=None, c0=None):
        """
        Forward pass through the LSTM model.

        :param x: The input tensor, shape (batch_size, sequence_length, input_size)
        :param h0: Optional initial hidden state (num_layers, batch_size, hidden_size)
        :param c0: Optional initial cell state (num_layers, batch_size, hidden_size)
        :return: The output tensor, shape (batch_size, output_size)
        """
        batch_size = x.size(0)
        sequence_length = x.size(1)

        if h0 is None:
            h0 = torch.randn(self.num_layers, batch_size, self.hidden_size, device=x.device)
        if c0 is None:
            c0 = torch.randn(self.num_layers, batch_size, self.hidden_size, device=x.device)

        # Initialize the hidden and cell states for the custom LSTM kernel
        # The custom kernel operates on a single layer at a time, so we need to
        # extract the weights and biases for the first layer.
        # For multi-layer LSTMs, the output of one layer becomes the input to the next.
        # We will handle this by iterating through the layers and using the output
        # of the previous layer as the input to the next.
        h_prev = h0[0] # Hidden state for the first layer
        c_prev = c0[0] # Cell state for the first layer

        # Iterate through the sequence
        for t in range(sequence_length):
            # Get the input slice for the current time step
            x_t = x[:, t, :] # Shape (batch_size, input_size)

            # Call the custom LSTM cell kernel
            h_out = self.lstm_custom.lstm_cell