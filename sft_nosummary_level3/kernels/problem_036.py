import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

lstm_kernel_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ float tanh_f(float x) {
    return tanhf(x);
}

__global__ void lstm_step_kernel(
    const float* input,
    const float* h_prev,
    const float* c_prev,
    float* h_next,
    float* c_next,
    float* W_ih,
    float* W_hh,
    float* b_ih,
    float* b_hh,
    int batch_size,
    int input_size,
    int hidden_size) {

    int batch_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx < batch_size) {
        // Input gate
        float i_t = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            i_t += input[batch_idx * input_size + k] * W_ih[k * hidden_size + 0];
        }
        for (int l = 0; l < hidden_size; ++l) {
            i_t += h_prev[batch_idx * hidden_size + l] * W_hh[l * hidden_size + 0];
        }
        i_t += b_ih[0];
        i_t = sigmoid(i_t);

        // Forget gate
        float f_t = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            f_t += input[batch_idx * input_size + k] * W_ih[k * hidden_size + 1];
        }
        for (int l = 0; l < hidden_size; ++l) {
            f_t += h_prev[batch_idx * hidden_size + l] * W_hh[l * hidden_size + 1];
        }
        f_t += b_ih[1];
        f_t = sigmoid(f_t);

        // Cell state
        float c_tilde = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            c_tilde += input[batch_idx * input_size + k] * W_ih[k * hidden_size + 2];
        }
        for (int l = 0; l < hidden_size; ++l) {
            c_tilde += h_prev[batch_idx * hidden_size + l] * W_hh[l * hidden_size + 2];
        }
        c_tilde += b_ih[2];
        c_tilde = tanh_f(c_tilde);

        c_next[batch_idx * hidden_size + batch_idx] = f_t * c_prev[batch_idx * hidden_size + batch_idx] + i_t * c_tilde;

        // Output gate
        float o_t = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            o_t += input[batch_idx * input_size + k] * W_ih[k * hidden_size + 3];
        }
        for (int l = 0; l < hidden_size; ++l) {
            o_t += h_prev[batch_idx * hidden_size + l] * W_hh[l * hidden_size + 3];
        }
        o_t += b_ih[3];
        o_t = sigmoid(o_t);

        h_next[batch_idx * hidden_size + batch_idx] = o_t * tanh_f(c_next[batch_idx * hidden_size + batch_idx]);
    }
}

torch::Tensor lstm_step_hip(
    torch::Tensor input,
    torch::Tensor h_prev,
    torch::Tensor c_prev,
    torch::Tensor W_ih,
    torch::Tensor W_hh,
    torch::Tensor b_ih,
    torch::Tensor b_hh) {

    auto batch_size = input.size(0);
    auto input_size = input.size(2);
    auto hidden_size = h_prev.size(2);

    auto h_next = torch::empty_like(h_prev);
    auto c_next = torch::empty_like(c_prev);

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    lstm_step_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        h_prev.data_ptr<float>(),
        c_prev.data_ptr<float>(),
        h_next.data_ptr<float>(),
        c_next.data_ptr<float>(),
        W_ih.data_ptr<float>(),
        W_hh.data_ptr<float>(),
        b_ih.data_ptr<float>(),
        b_hh.data_ptr<float>(),
        batch_size,
        input_size,
        hidden_size);

    return h_next;
}
"""

lstm_step = load_inline(
    name="lstm_step",
    cpp_sources=lstm_kernel_cpp_source,
    functions=["lstm_step_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super(ModelNew, self).__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.dropout = dropout

        self.lstm_cells = nn.ModuleList([
            nn.LSTMCell(input_size if layer == 0 else hidden_size, hidden_size)
            for layer in range(num_layers)
        ])
        
        self.fc = nn.Linear(hidden_size, output_size)
        self.lstm_step = lstm_step

    def forward(self, x, h0, c0):
        batch_size, seq_length, input_size = x.size()

        all_hiddens = []
        current_hiddens = [(h0[i], c0[i]) for i in range(self.num_layers)]

        for t in range(seq_length):
            current_input = x[:, t, :]
            new_hiddens = []

            for layer in range(self.num_layers):
                h_prev, c_prev = current_hiddens[layer]
                if layer == 0:
                    # For the first layer, the input is the current_input
                    h_next = self.lstm_cells[layer](current_input, (h_prev, c_prev))
                else:
                    # For subsequent layers, the input is the hidden state from the previous layer
                    # We need to call our custom HIP kernel for this step
                    h_next = self.lstm_step.lstm_step_hip(
                        current_input.unsqueeze(0),
                        h_prev.unsqueeze(0),
                        c_prev.unsqueeze(0),
                        self.lstm_cells[layer].weight_ih_l0,
                        self.lstm_cells[layer].weight_hh_l0,
                        self.lstm_cells[layer].bias_ih_l0,
                        self.lstm_cells[layer].bias_hh_l0
                    ).squeeze(0)
                
                new_hiddens.append((h_next, self.lstm_cells[layer].bias_hh_l0))
                current_input = h_next

            current_hiddens = new_hiddens
            all_hiddens.append(current_hiddens[-1][0])

        all_hiddens = torch.stack(all_hiddens, dim=0)  # (seq_length, batch_size, hidden_size)
        final_output = self.fc(all_hiddens[-1, :, :])  # (batch_size, output_size)

        return current_hiddens[-1][0]