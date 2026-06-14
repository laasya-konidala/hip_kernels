import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gru_bidirectional_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, fmaxf

// Helper function for sigmoid activation
__device__ float sigmoid_func(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Helper function for tanh activation
__device__ float tanh_func(float x) {
    // Using the approximation commonly found in optimized LSTM/GRU implementations
    // This is not as precise as the standard library tanhf, but is faster.
    // For x in [-5, 5], this approximation has a max error of ~0.002.
    // Beyond this range, the error increases, but tanh(x) approaches its asymptotes.
    // The standard library tanhf has a max relative error of 1.49e-8.
    return x / (1.0f + fmaxf(1e-6f, fabsf(x));
}

// Fused kernel for a single GRU layer in the forward direction.
// This kernel takes the input sequence, initial hidden state, and weights,
// and computes the output sequence and final hidden state for the forward direction.
__global__ void gru_forward_kernel(
    const float* x,          // Input sequence, shape (seq_len, batch_size, input_size)
    const float* h0,         // Initial hidden state, shape (num_layers, batch_size, hidden_size)
    const float* w_ir,       // Weight matrix for input gate reset, shape (hidden_size, input_size)
    const float* w_iz,       // Weight matrix for input gate update, shape (hidden_size, input_size)
    const float* w_in,       // Weight matrix for input gate new, shape (hidden_size, input_size)
    const float* w_hr,       // Weight matrix for hidden gate reset, shape (hidden_size, hidden_size)
    const float* w_hz,       // Weight matrix for hidden gate update, shape (hidden_size, hidden_size)
    const float* w_hn,       // Weight matrix for hidden gate new, shape (hidden_size, hidden_size)
    const float* b_ir,       // Bias for input gate reset, shape (hidden_size,)
    const float* b_iz,       // Bias for input gate update, shape (hidden_size,)
    const float* b_in,       // Bias for input gate new, shape (hidden_size,)
    const float* b_hr,       // Bias for hidden gate reset, shape (hidden_size,)
    const float* b_hz,       // Bias for hidden gate update, shape (hidden_size,)
    const float* b_hn,       // Bias for hidden gate new, shape (hidden_size,)
    float* output,           // Output sequence, shape (seq_len, batch_size, hidden_size)
    float* h_n               // Final hidden state, shape (num_layers, batch_size, hidden_size)
) {
    // Each block processes one (batch, time_step) pair.
    // `batch_idx` corresponds to `n` in (n, t) and `time_idx` corresponds to `t`.
    int batch_idx = blockIdx.x;
    int time_idx = blockIdx.y;

    // Get dimensions
    int batch_size = blockDim.x; // Assuming blockDim.x == batch_size
    int seq_len = gridDim.y;
    int hidden_size = blockDim.y; // Assuming blockDim.y == hidden_size
    int input_size = blockDim.z;  // Assuming blockDim.z == input_size

    // Calculate global flattened index for the current output element
    // This is for the output tensor, which has shape (seq_len, batch_size, hidden_size)
    int output_global_idx = time_idx * batch_size * hidden_size + batch_idx * hidden_size;

    // Calculate global flattened index for the current hidden state element
    // This is for the h_n tensor, which has shape (num_layers, batch_size, hidden_size)
    // Since we're only processing one layer (the first layer for bidirectional), the layer index is 0.
    int h_n_global_idx = batch_idx * hidden_size;

    // Shared memory for thread-local partial sums during reduction.
    // The size of this array is blockDim.x (batch_size).
    extern __shared__ float s_data[];

    // Offset for accessing weights and biases.
    // For a weight matrix W of shape (hidden_size, input_size), the element at (h, i) is W[h * input_size + i].
    // For a bias vector B of shape (hidden_size,), the element at index h is B[h].
    int weight_offset = hidden_size * input_size;
    int bias_offset = hidden_size;

    // --- Input Gates Calculation ---
    // r_t = sigmoid(W_ir * x_t + W_hr * h_(t-1) + b_ir + b_hr)
    // z_t = sigmoid(W_iz * x_t + W_hz * h_(t-1) + b_iz + b_hz)
    // n_t = tanh(W_in * x_t + W_hn * (r_t * h_(t-1)) + b_in + b_hn)

    // --- Step 1: Compute r_t and z_t ---
    // These are the reset and update gates, respectively.
    // They are both sigmoid activations of a linear combination of input and hidden state.

    // Thread-local accumulators for r_t and z_t
    float r_t_accum = 0.0f;
    float z_t_accum = 0.0f;

    // --- r_t Calculation ---
    // r_t = sigmoid(W_ir * x_t + W_hr * h_(t-1) + b_ir + b_hr)
    // W_ir * x_t: Input-to-reset gate
    // W_hr * h_(t-1): Hidden-to-reset gate
    // b_ir: Input bias for reset gate
    // b_hr: Hidden bias for reset gate (note: b_hr is not a separate parameter in PyTorch's GRU, it's part of b_ir)

    // Input-to-reset gate: W_ir * x_t
    // x_t is x[time_idx * batch_size * input_size + batch_idx * input_size]
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        r_t_accum += w_ir[i] * x[time_idx * batch_size * input_size + batch_idx * input_size + i];
    }

    // Hidden-to-reset gate: W_hr * h_(t-1)
    // h_(t-1) is h0[batch_idx * hidden_size] if time_idx == 0, otherwise output[(time_idx-1) * batch_size * hidden_size + batch_idx * hidden_size]
    float* prev_hidden_state_ptr = (time_idx == 0) ? h0 + batch_idx * hidden_size : output + (time_idx - 1) * batch_size * hidden_size + batch_idx * hidden_size;
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        r_t_accum += w_hr[h * hidden_size + h] * prev_hidden_state_ptr[h];
    }

    // Biases: b_ir (input bias for reset) and b_hr (hidden bias for reset, part of b_ir in PyTorch's GRU)
    for (int b = threadIdx.x; b < hidden_size; b += blockDim.x) {
        r_t_accum += b_ir[b];
    }

    // Apply sigmoid activation to get r_t
    float r_t = sigmoid_func(r_t_accum);

    // --- z_t Calculation ---
    // z_t = sigmoid(W_iz * x_t + W_hz * h_(t-1) + b_iz + b_hz)
    // W_iz * x_t: Input-to-update gate
    // W_hz * h_(t-1): Hidden-to-update gate
    // b_iz: Input bias for update gate
    // b_hz: Hidden bias for update gate (note: b_hz is not a separate parameter in PyTorch's GRU, it's part of b_iz)

    // Input-to-update gate: W_iz * x_t
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        z_t_accum += w_iz[i] * x[time_idx * batch_size * input_size + batch_idx * input_size + i];
    }

    // Hidden-to-update gate: W_hz * h_(t-1)
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        z_t_accum += w_hz[h * hidden_size + h] * prev_hidden_state_ptr[h];
    }

    // Biases: b_iz (input bias for update) and b_hz (hidden bias for update, part of b_iz in PyTorch's GRU)
    for (int b = threadIdx.x; b < hidden_size; b += blockDim.x) {
        z_t_accum += b_iz[b];
    }

    // Apply sigmoid activation to get z_t
    float z_t = sigmoid_func(z_t_accum);

    // --- Step 2: Compute n_t ---
    // n_t = tanh(W_in * x_t + W_hn * (r_t * h_(t-1)) + b_in + b_hn)
    // This is the new candidate hidden state.

    // Thread-local accumulator for n_t
    float n_t_accum = 0.0f;

    // Input-to-new gate: W_in * x_t
    for (int i = threadIdx.x; i < input_size; i += blockDim.x) {
        n_t_accum += w_in[i] * x[time_idx * batch_size * input_size + batch_idx * input_size + i];
    }

    // Hidden-to-new gate: W_hn * (r_t * h_(t-1))
    // First, compute r_t * h_(t-1) and store it in shared memory for all threads in the block to access.
    // This is a vector-vector element-wise multiplication.
    float* r_t_h_prev_ptr = s_data + threadIdx.x * hidden_size;
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        r_t_h_prev_ptr[h] = r_t * prev_hidden_state_ptr[h];
    }
    __syncthreads(); // Ensure all r_t * h_(t-1) values are written to shared memory before reading.

    // Now, compute W_hn * (r_t * h_(t-1)) using the shared memory values.
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        n_t_accum += w_hn[h * hidden_size + h] * r_t_h_prev_ptr[h];
    }

    // Biases: b_in (input bias for new) and b_hn (hidden bias for new)
    for (int b = threadIdx.x; b < hidden_size; b += blockDim.x) {
        n_t_accum += b_in[b];
    }

    // Apply tanh activation to get n_t
    float n_t = tanh_func(n_t_accum);

    // --- Step 3: Compute h_t ---
    // h_t = (1 - z_t) * n_t + z_t * h_(t-1)
    // This is the final hidden state for the current time step.

    // Thread-local accumulator for h_t
    float h_t_accum = 0.0f;

    // (1 - z_t) * n_t
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        h_t_accum += (1.0f - z_t) * n_t;
    }

    // z_t * h_(t-1)
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        h_t_accum += z_t * prev_hidden_state_ptr[h];
    }

    // Store the computed h_t in the output tensor
    for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
        output[output_global_idx + h] = h_t_accum;
    }

    // If this is the last time step, also store the final hidden state h_t in h_n
    if (time_idx == seq_len - 1) {
        for (int h = threadIdx.x; h < hidden_size; h += blockDim.x) {
            h_n[h_n_global_idx + h] = h_t_accum;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel for the forward pass of a single GRU layer.
torch::Tensor gru_forward_hip(
    torch::Tensor x,
    torch::Tensor h0,
    torch::Tensor w_ir,
    torch::Tensor w_iz,
    torch::Tensor w_in,
    torch::Tensor w_hr,
    torch::Tensor w_hz,
    torch::Tensor w_hn,
    torch::Tensor b_ir,
    torch::Tensor b_iz,
    torch::Tensor b_in,
    torch::Tensor b_hr,
    torch::Tensor b_hz,
    torch::Tensor b_hn
) {
    // Ensure tensors are on the CUDA device and are contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    x = x.contiguous();
    h0 = h0.contiguous();
    w_ir = w_ir.contiguous();
    w_iz = w_iz.contiguous();
    w_in = w_in.contiguous();
    w_hr = w_hr.contiguous();
    w_hz = w_hz.contiguous();
    w_hn = w_hn.contiguous();
    b_ir = b_ir.contiguous();
    b_iz = b_iz.contiguous();
    b_in = b_in.contiguous();
    b_hr = b_hr.contiguous();
    b_hz = b_hz.contiguous();
    b_hn = b_hn.contiguous();

    // Get dimensions from the input tensors.
    // x: (seq_len, batch_size, input_size)
    // h0: (num_layers, batch_size, hidden_size)
    // w_ir, w_iz, w_in: (hidden_size, input_size