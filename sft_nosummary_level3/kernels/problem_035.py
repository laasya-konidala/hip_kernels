import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

lstm_cell_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void lstm_cell_kernel(
    const float* input_gate_w, const float* input_gate_u, const float* input_gate_b,
    const float* forget_gate_w, const float* forget_gate_u, const float* forget_gate_b,
    const float* cell_gate_w, const float* cell_gate_u, const float* cell_gate_b,
    const float* output_gate_w, const float* output_gate_u, const float* output_gate_b,
    const float* x, const float* prev_h, const float* prev_c,
    float* i_out, float* f_out, float* g_out, float* o_out, float* next_c, float* next_h,
    int batch_size, int input_size, int hidden_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        // Input gate
        float i_sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            i_sum += input_gate_w[k * hidden_size] * x[idx * input_size + k];
        }
        for (int k = 0; k < hidden_size; ++k) {
            i_sum += input_gate_u[k * hidden_size] * prev_h[idx * hidden_size + k];
        }
        i_out[idx * hidden_size + idx] = 1.0f / (1.0f + expf(-i_sum - input_gate_b[idx]));

        // Forget gate
        float f_sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            f_sum += forget_gate_w[k * hidden_size] * x[idx * input_size + k];
        }
        for (int k = 0; k < hidden_size; ++k) {
            f_sum += forget_gate_u[k * hidden_size] * prev_h[idx * hidden_size + k];
        }
        f_out[idx * hidden_size + idx] = 1.0f / (1.0f + expf(-f_sum - forget_gate_b[idx]));

        // Cell gate
        float g_sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            g_sum += cell_gate_w[k * hidden_size] * x[idx * input_size + k];
        }
        for (int k = 0; k < hidden_size; ++k) {
            g_sum += cell_gate_u[k * hidden_size] * prev_h[idx * hidden_size + k];
        }
        g_out[idx * hidden_size + idx] = tanhf(g_sum - cell_gate_b[idx]);

        // Output gate
        float o_sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            o_sum += output_gate_w[k * hidden_size] * x[idx * input_size + k];
        }
        for (int k = 0; k < hidden_size; ++k) {
            o_sum += output_gate_u[k * hidden_size] * prev_h[idx * hidden_size + k];
        }
        o_out[idx * hidden_size + idx] = 1.0f / (1.0f + expf(-o_sum - output_gate_b[idx]));

        // Next cell state
        next_c[idx * hidden_size + idx] = f_out[idx * hidden_size + idx] * prev_c[idx * hidden_size + idx] +
                                          i_out[idx * hidden_size + idx] * g_out[idx * hidden_size + idx];

        // Next hidden state
        next_h[idx * hidden_size + idx] = o_out[idx * hidden_size + idx] * tanhf(next_c[idx * hidden_size + idx]);
    }
}

torch::Tensor lstm_cell_hip(
    torch::Tensor input_gate_w, torch::Tensor input_gate_u, torch::Tensor input_gate_b,
    torch::Tensor forget_gate_w, torch::Tensor forget_gate_u, torch::Tensor forget_gate_b,
    torch::Tensor cell_gate_w, torch::Tensor cell_gate_u, torch::Tensor cell_gate_b,
    torch::Tensor output_gate_w, torch::Tensor output_gate_u, torch::Tensor output_gate_b,
    torch::Tensor x, torch::Tensor prev_h, torch::Tensor prev_c) {

    auto batch_size = x.size(0);
    auto input_size = x.size(2);
    auto hidden_size = prev_h.size(2);

    auto i_out = torch::empty({batch_size, hidden_size}, x.options());
    auto f_out = torch::empty({batch_size, hidden_size}, x.options());
    auto g_out = torch::empty({batch_size, hidden_size}, x.options());
    auto o_out = torch::empty({batch_size, hidden_size}, x.options());
    auto next_c = torch::empty({batch_size, hidden_size}, x.options());
    auto next_h = torch::empty({batch_size, hidden_size}, x.options());

    const int block_size = 256;
    const int num_blocks = batch_size;

    lstm_cell_kernel<<<num_blocks, block_size>>>(
        input_gate_w.data_ptr<float>(), input_gate_u.data_ptr<float>(), input_gate_b.data_ptr<float>(),
        forget_gate_w.data_ptr<float>(), forget_gate_u.data_ptr<float>(), forget_gate_b.data_ptr<float>(),
        cell_gate_w.data_ptr<float>(), cell_gate_u.data_ptr<float>(), cell_gate_b.data_ptr<float>(),
        output_gate_w.data_ptr<float>(), output_gate_u.data_ptr<float>(), output_gate_b.data_ptr<float>(),
        x.data_ptr<float>(), prev_h.data_ptr<float>(), prev_c.data_ptr<float>(),
        i_out.data_ptr<float>(), f_out.data_ptr<float>(), g_out.data_ptr<float>(), o_out.data_ptr<float>(),
        next_c.data_ptr<float>(), next_h.data_ptr<float>(),
        batch_size, input_size, hidden_size);

    return std::make_tuple(next_c, next_h);
}
"""

lstm_cell = load_inline(
    name="lstm_cell",
    cpp_sources=lstm_cell_cpp_source,
    functions=["lstm_cell_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super(ModelNew, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.dropout = dropout
        self.lstm_cells = nn.ModuleList()
        self.fcs = nn.ModuleList()

        for layer in range(num_layers):
            input_dim = input_size if layer == 0 else hidden_size
            self.lstm_cells.append(nn.LSTMCell(input_dim, hidden_size))
            self.fcs.append(nn.Linear(hidden_size, output_size))

        self.lstm_cell_hip = lstm_cell

    def forward(self, x, h0=None, c0=None):
        batch_size = x.size(0)
        sequence_length = x.size(1)
        input_size = x.size(2)

        if h0 is None:
            h0 = torch.randn(self.num_layers, batch_size, self.hidden_size, device=x.device)
        if c0 is None:
            c0 = torch.randn(self.num_layers, batch_size, self.hidden_size, device=x.device)

        all_outputs = []

        for t in range(sequence_length):
            current_input = x[:, t, :]
            hiddens = []
            cells = []

            for layer in range(self.num_layers):
                prev_h = h0[layer]
                prev_c = c0[layer]

                if layer == 0:
                    # First layer uses the current input
                    next_c, next_h = self.lstm_cell_hip.lstm_cell_hip(
                        self.lstm_cells[layer].weight_ih,
                        self.lstm_cells[layer].weight_hh,
                        self.lstm_cells[layer].bias_ih,
                        self.lstm_cells[layer].weight_if,
                        self.lstm_cells[layer].weight_hf,
                        self.lstm_cells[layer].bias_if,
                        self.lstm_cells[layer].weight_ig,
                        self.lstm_cells[layer].weight_hg,
                        self.lstm_cells[layer].bias_ig,
                        self.lstm_cells[layer].weight_io,
                        self.lstm_cells[layer].weight_ho,
                        self.lstm_cells[layer].bias_io,
                        current_input, prev_h, prev_c
                    )
                else:
                    # Subsequent layers use the previous hidden state from the same layer
                    next_c, next_h = self.lstm_cell_hip.lstm_cell_hip(
                        self.lstm_cells[layer].weight_ih,
                        self.lstm_cells[layer].weight_hh,
                        self.lstm_cells[layer].bias_ih,
                        self.lstm_cells[layer].weight_if,
                        self.lstm_cells[layer].weight_hf,
                        self.lstm_cells[layer].bias_if,
                        self.lstm_cells[layer].weight_ig,
                        self.lstm_cells[layer].weight_hg,
                        self.lstm_cells[layer].bias_ig,
                        self.lstm_cells[layer].weight_io,
                        self.lstm_cells[layer].weight_ho,
                        self.lstm_cells[layer].bias_io,
                        hiddens[-1], prev_h, prev_c
                    )

                hiddens.append(next_h)
                cells.append(next_c)

            # Store the hidden states for the final layer for the entire sequence
            all_outputs.append(hiddens[-1])

        # Concatenate all time steps' outputs and apply the final linear layer
        final_output = torch.stack(all_outputs, dim=1)  # (batch_size, sequence_length, hidden_size)
        final_output = self.fcs[-1](final_output[:, -1, :])  # (batch_size, output_size)

        return final_output