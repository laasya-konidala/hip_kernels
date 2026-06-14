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
    const float* x, const float* prev_c, const float* prev_h,
    float* i_out, float* f_out, float* g_out, float* o_out, float* c_out, float* h_out,
    int batch_size, int input_size, int hidden_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        // Input gate
        float i_sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            i_sum += input_gate_w[k * hidden_size + idx] * x[idx * input_size + k];
        }
        for (int k = 0; k < hidden_size; ++k) {
            i_sum += input_gate_u[k * hidden_size + idx] * prev_h[idx * hidden_size + k];
        }
        i_out[idx * hidden_size + idx] = 1.0f / (1.0f + expf(-i_sum - input_gate_b[idx]));

        // Forget gate
        float f_sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            f_sum += forget_gate_w[k * hidden_size + idx] * x[idx * input_size + k];
        }
        for (int k = 0; k < hidden_size; ++k) {
            f_sum += forget_gate_u[k * hidden_size + idx] * prev_h[idx * hidden_size + k];
        }
        f_out[idx * hidden_size + idx] = 1.0f / (1.0f + expf(-f_sum - forget_gate_b[idx]));

        // Cell gate
        float g_sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            g_sum += cell_gate_w[k * hidden_size + idx] * x[idx * input_size + k];
        }
        for (int k = 0; k < hidden_size; ++k) {
            g_sum += cell_gate_u[k * hidden_size + idx] * prev_h[idx * hidden_size + k];
        }
        g_out[idx * hidden_size + idx] = tanhf(g_sum - cell_gate_b[idx]);

        // Output gate
        float o_sum = 0.0f;
        for (int k = 0; k < input_size; ++k) {
            o_sum += output_gate_w[k * hidden_size + idx] * x[idx * input_size + k];
        }
        for (int k = 0; k < hidden_size; ++k) {
            o_sum += output_gate_u[k * hidden_size + idx] * prev_h[idx * hidden_size + k];
        }
        o_out[idx * hidden_size + idx] = 1.0f / (1.0f + expf(-o_sum - output_gate_b[idx]));

        // Cell state
        c_out[idx * hidden_size + idx] = f_out[idx * hidden_size + idx] * prev_c[idx * hidden_size + idx] +
                                         i_out[idx * hidden_size + idx] * g_out[idx * hidden_size + idx];

        // Hidden state
        h_out[idx * hidden_size + idx] = o_out[idx * hidden_size + idx] * tanhf(c_out[idx * hidden_size + idx]);
    }
}

torch::Tensor lstm_cell_hip(
    torch::Tensor input_gate_w, torch::Tensor input_gate_u, torch::Tensor input_gate_b,
    torch::Tensor forget_gate_w, torch::Tensor forget_gate_u, torch::Tensor forget_gate_b,
    torch::Tensor cell_gate_w, torch::Tensor cell_gate_u, torch::Tensor cell_gate_b,
    torch::Tensor output_gate_w, torch::Tensor output_gate_u, torch::Tensor output_gate_b,
    torch::Tensor x, torch::Tensor prev_c, torch::Tensor prev_h) {

    auto batch_size = x.size(0);
    auto input_size = x.size(2);
    auto hidden_size = input_gate_w.size(1);

    auto i_out = torch::empty({batch_size, hidden_size}, x.options());
    auto f_out = torch::empty({batch_size, hidden_size}, x.options());
    auto g_out = torch::empty({batch_size, hidden_size}, x.options());
    auto o_out = torch::empty({batch_size, hidden_size}, x.options());
    auto c_out = torch::empty({batch_size, hidden_size}, x.options());
    auto h_out = torch::empty({batch_size, hidden_size}, x.options());

    const int block_size = 256;
    const int num_blocks = batch_size;

    lstm_cell_kernel<<<num_blocks, block_size>>>(
        input_gate_w.data_ptr<float>(), input_gate_u.data_ptr<float>(), input_gate_b.data_ptr<float>(),
        forget_gate_w.data_ptr<float>(), forget_gate_u.data_ptr<float>(), forget_gate_b.data_ptr<float>(),
        cell_gate_w.data_ptr<float>(), cell_gate_u.data_ptr<float>(), cell_gate_b.data_ptr<float>(),
        output_gate_w.data_ptr<float>(), output_gate_u.data_ptr<float>(), output_gate_b.data_ptr<float>(),
        x.data_ptr<float>(), prev_c.data_ptr<float>(), prev_h.data_ptr<float>(),
        i_out.data_ptr<float>(), f_out.data_ptr<float>(), g_out.data_ptr<float>(), o_out.data_ptr<float>(),
        c_out.data_ptr<float>(), h_out.data_ptr<float>(),
        batch_size, input_size, hidden_size);

    return h_out;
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
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.dropout = dropout
        self.dropout_layer = nn.Dropout(dropout) if dropout > 0 else None

        self.lstm_cells = nn.ModuleList()
        for layer in range(num_layers):
            input_dim = input_size if layer == 0 else hidden_size
            self.lstm_cells.append(nn.LSTMCell(input_dim, hidden_size))

        self.fc = nn.Linear(hidden_size, output_size)
        self.lstm_cell_hip = lstm_cell

    def forward(self, x, h0, c0):
        batch_size, seq_length, input_size = x.size()
        h_outs = []
        c_outs = []

        for layer in range(self.num_layers):
            h_out = torch.zeros(batch_size, self.hidden_size, device=x.device)
            c_out = torch.zeros(batch_size, self.hidden_size, device=x.device)
            h_outs.append(h_out)
            c_outs.append(c_out)

        for t in range(seq_length):
            current_input = x[:, t, :]
            for layer in range(self.num_layers):
                prev_h = h_outs[layer]
                prev_c = c_outs[layer]

                if layer == 0:
                    # First layer uses the input directly
                    h_outs[layer], c_outs[layer] = self.lstm_cells[layer](current_input, (prev_h, prev_c))
                else:
                    # Subsequent layers use the output of the previous layer
                    if self.dropout and layer > 0 and t > 0:
                        current_input = self.dropout_layer(current_input)
                    h_outs[layer], c_outs[layer] = self.lstm_cells[layer](h_outs[layer - 1], (prev_h, prev_c))

        final_output = self.fc(h_outs[-1])
        return final_output