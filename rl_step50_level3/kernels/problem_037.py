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
#include <cmath> // For tanhf, expf, logf

// Helper function for sigmoid activation
__device__ float sigmoidf_custom(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Custom kernel for LSTM cell forward pass
// This kernel computes the new hidden state (h_t) and cell state (c_t)
// for a single time step, for a batch of sequences.
// It processes one row (batch element) per thread.
__global__ void lstm_cell_forward_kernel(
    const float* x_t,    // Input at time t, shape (batch_size, input_size)
    const float* h_prev, // Hidden state at previous time step, shape (batch_size, hidden_size)
    const float* c_prev, // Cell state at previous time step, shape (batch_size, hidden_size)
    const float* w_ih,   // Input-hidden weight matrix, shape (4*hidden_size, input_size)
    const float* w_hh,   // Hidden-hidden weight matrix, shape (4*hidden_size, hidden_size)
    const float* b_ih,   // Input-hidden bias, shape (4*hidden_size)
    const float* b_hh,   // Hidden-hidden bias, shape (4*hidden_size)
    float* h_t,          // Output hidden state at time t, shape (batch_size, hidden_size)
    float* c_t           // Output cell state at time t, shape (batch_size, hidden_size)
) {
    // Each thread processes one batch element (row)
    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of batch elements
    int total_batch_elements = gridDim.x * blockDim.x;

    // Iterate over batch elements
    if (batch_idx < total_batch_elements) {
        // Offset for the current batch element
        long long offset = (long long)batch_idx;

        // Pointers to the current input, previous hidden, and previous cell states for this batch element
        const float* x_t_batch = x_t + offset * input_size;
        const float* h_prev_batch = h_prev + offset * hidden_size;
        const float* c_prev_batch = c_prev + offset * hidden_size;

        // Pointers to the output hidden and cell states for this batch element
        float* h_t_batch = h_t + offset * hidden_size;
        float* c_t_batch = c_t + offset * hidden_size;

        // Temporary arrays for the four gates (i, f, g, o) and their activations
        // These are of shape (hidden_size)
        extern __shared__ float s_gate_inputs[];
        float* i_gate_inputs = s_gate_inputs;
        float* f_gate_inputs = s_gate_inputs + hidden_size;
        float* g_gate_inputs = s_gate_inputs + 2 * hidden_size;
        float* o_gate_inputs = s_gate_inputs + 3 * hidden_size;

        // Calculate input gate (i_t)
        // i_t = sigmoid(W_ii * x_t + b_ii + W_hi * h_prev + b_hi)
        // i_gate_inputs = W_ii * x_t + b_ii + W_hi * h_prev + b_hi
        // W_ii is the first hidden_size rows of w_ih
        // W_hi is the first hidden_size rows of w_hh
        // b_ii is the first hidden_size elements of b_ih
        // b_hi is the first hidden_size elements of b_hh
        matrix_vector_mul_kernel<<<1, hidden_size, hidden_size * sizeof(float)>>>(
            w_ih, x_t_batch, b_ih, i_gate_inputs, hidden_size, input_size, hidden_size);
        matrix_vector_mul_kernel<<<1, hidden_size, hidden_size * sizeof(float)>>>(
            w_hh, h_prev_batch, b_hh, i_gate_inputs, hidden_size, hidden_size, hidden_size, true);
        for (int i = 0; i < hidden_size; ++i) {
            i_gate_inputs[i] = sigmoidf_custom(i_gate_inputs[i]);
        }

        // Calculate forget gate (f_t)
        // f_t = sigmoid(W_if * x_t + b_if + W_hf * h_prev + b_hf)
        // f_gate_inputs = W_if * x_t + b_if + W_hf * h_prev + b_hf
        // W_if is the next hidden_size rows of w_ih
        // W_hf is the next hidden_size rows of w_hh
        // b_if is the next hidden_size elements of b_ih
        // b_hf is the next hidden_size elements of b_hh
        matrix_vector_mul_kernel<<<1, hidden_size, hidden_size * sizeof(float)>>>(
            w_ih + hidden_size * input_size, x_t_batch, b_ih + hidden_size, f_gate_inputs, hidden_size, input_size, hidden_size);
        matrix_vector_mul_kernel<<<1, hidden_size, hidden_size * sizeof(float)>>>(
            w_hh + hidden_size * hidden_size, h_prev_batch, b_hh + hidden_size, f_gate_inputs, hidden_size, hidden_size, hidden_size, true);
        for (int i = 0; i < hidden_size; ++i) {
            f_gate_inputs[i] = sigmoidf_custom(f_gate_inputs[i]);
        }

        // Calculate cell candidate (g_t)
        // g_t = tanh(W_ig * x_t + b_ig + W_hg * h_prev + b_hg)
        // g_gate_inputs = W_ig * x_t + b_ig + W_hg * h_prev + b_hg
        // W_ig is the next hidden_size rows of w_ih
        // W_hg is the next hidden_size rows of w_hh
        // b_ig is the next hidden_size elements of b_ih
        // b_hg is the next hidden_size elements of b_hh
        matrix_vector_mul_kernel<<<1, hidden_size, hidden_size * sizeof(float)>>>(
            w_ih + 2 * hidden_size * input_size, x_t_batch, b_ih + 2 * hidden_size, g_gate_inputs, hidden_size, input_size, hidden_size);
        matrix_vector_mul_kernel<<<1, hidden_size, hidden_size * sizeof(float)>>>(
            w_hh + 2 * hidden_size * hidden_size, h_prev_batch, b_hh + 2 * hidden_size, g_gate_inputs, hidden_size, hidden_size, hidden_size, true);
        for (int i = 0; i < hidden_size; ++i) {
            g_gate_inputs[i] = tanhf(g_gate_inputs[i]);
        }

        // Calculate output gate (o_t)
        // o_t = sigmoid(W_io * x_t + b_io + W_ho * h_prev + b_ho)
        // o_gate_inputs = W_io * x_t + b_io + W_ho * h_prev + b_ho
        // W_io is the last hidden_size rows of w_ih
        // W_ho is the last hidden_size rows of w_hh
        // b_io is the last hidden_size elements of b_ih
        // b_ho is the last hidden_size elements of b_hh
        matrix_vector_mul_kernel<<<1, hidden_size, hidden_size * sizeof(float)>>>(
            w_ih + 3 * hidden_size * input_size, x_t_batch, b_ih + 3 * hidden_size, o_gate_inputs, hidden_size, input_size, hidden_size);
        matrix_vector_mul_kernel<<<1, hidden_size, hidden_size * sizeof(float)>>>(
            w_hh + 3 * hidden_size * hidden_size, h_prev_batch, b_hh + 3 * hidden_size, o_gate_inputs, hidden_size, hidden_size, hidden_size, true);
        for (int i = 0; i < hidden_size; ++i) {
            o_gate_inputs[i] = sigmoidf_custom(o_gate_inputs[i]);
        }

        // Calculate new cell state (c_t)
        // c_t = f_t * c_prev + i_t * g_t
        for (int i = 0; i < hidden_size; ++i) {
            c_t_batch[i] = f_gate_inputs[i] * c_prev_batch[i] + i_gate_inputs[i] * g_gate_inputs[i];
        }

        // Calculate new hidden state (h_t)
        // h_t = o_t * tanh(c_t)
        for (int i = 0; i < hidden_size; ++i) {
            h_t_batch[i] = o_gate_inputs[i] * tanhf(c_t_batch[i]);
        }
    }
}

// Custom kernel for matrix-vector multiplication
// This kernel computes the product of a matrix A and a vector x, and adds a bias vector b.
// The result is stored in an output vector y.
// It processes one element of the output vector per thread.
__global__ void matrix_vector_mul_kernel(
    const float* A, // Input matrix, shape (M, N)
    const float* x, // Input vector, shape (N)
    const float* b, // Input bias vector, shape (M)
    float* y,      // Output vector, shape (M)
    int M,         // Number of rows in A and elements in y
    int N,         // Number of columns in A and elements in x
    int LDA,       // Leading dimension of A (usually M or greater)
    bool transpose_A = false // If true, A is transposed (N, M) and LDA is its leading dimension
) {
    // Each thread processes one element of the output vector y
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the output vector
    int total_elements = gridDim.x * blockDim.x;

    // Iterate over output elements
    if (idx < total_elements) {
        float sum = 0.0f;
        // Calculate the dot product for y[idx]
        // y[idx] = sum_k (A[idx][k] * x[k]) + b[idx]
        // If transpose_A is true, A is (N, M), so A[idx][k] becomes A[k][idx]
        for (int k = 0; k < N; ++k) {
            float a_val = transpose_A ? A[k * LDA + idx] : A[idx * LDA + k];
            sum += a_val * x[k];
        }
        y[idx] = sum + b[idx];
    }
}

// PyTorch wrapper for the custom LSTM cell forward kernel
std::vector<torch::Tensor> lstm_cell_forward_hip(
    torch::Tensor x_t,
    torch::Tensor h_prev,
    torch::Tensor c_prev,
    torch::Tensor w_ih,
    torch::Tensor w_hh,
    torch::Tensor b_ih,
    torch::Tensor b_hh
) {
    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernels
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

    // Create output tensors on the same device and with the same options (dtype, device) as input x_t
    auto h_t = torch::zeros_like(h_prev);
    auto c_t = torch::zeros_like(c_prev);

    // Calculate kernel launch parameters
    // Each block processes one batch element, so the number of blocks equals batch_size
    int num_blocks = batch_size;
    const int block_size = 256; // A common and generally efficient block size

    // Dynamically allocated shared memory size per block for the lstm_cell_forward_kernel
    // It needs 4 * hidden_size floats for the gate inputs
    size_t shared_mem_bytes = 4 * hidden_size * sizeof(float);

    // Launch the custom LSTM cell forward kernel
    // The gridDim.x is num_blocks, and each block has block_size threads.
    // The shared_mem_bytes argument is used for dynamically allocated shared memory.
    lstm_cell_forward_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x_t.data_ptr<float>(),     // Input at time t
        h_prev.data_ptr<float>(),  // Hidden state at previous time step
        c_prev.data_ptr<float>(),  // Cell state at previous time step
        w_ih.data_ptr<float>(),    // Input-hidden weight matrix
        w_hh.data_ptr<float>(),    // Hidden-hidden weight matrix
        b_ih.data_ptr<float>(),    // Input-hidden bias
        b_hh.data_ptr<float>(),    // Hidden-hidden bias
        h_t.data_ptr<float>(),     // Output hidden state at time t
        c_t.data_ptr<float>()      // Output cell state at time t
    );

    return {h_t, c_t};
}
"""

# Load the custom LSTM kernel
lstm_custom = load_inline(
    name="lstm_custom",
    cpp_sources=lstm_custom_cpp_source,
    functions=["lstm_cell_forward_hip"],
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
        :param dropout: If non-zero, introduces a Dropout layer on the outputs of each LSTM layer except the last layer, with dropout probability equal to `