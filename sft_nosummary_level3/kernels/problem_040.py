import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gru_hidden_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void gru_hidden_kernel(
    const float* x,
    const float* h_prev,
    float* h_next,
    const float* w_ir, const float* w_iz, const float* w_in,
    const float* w_hr, const float* w_hz, const float* w_hn,
    int seq_len, int batch_size, int input_size, int hidden_size) {

    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        for (int t = 0; t < seq_len; ++t) {
            int input_offset = t * batch_size * input_size + batch_idx * input_size;
            int hidden_offset = t * batch_size * hidden_size + batch_idx * hidden_size;
            int prev_hidden_offset = (t - 1) * batch_size * hidden_size + batch_idx * hidden_size;

            // Input gate
            float r_tilde_sum = 0.0f;
            float z_tilde_sum = 0.0f;
            float n_tilde_sum = 0.0f;

            // W_ir @ x_t
            for (int k = 0; k < input_size; ++k) {
                r_tilde_sum += w_ir[k * hidden_size] * x[input_offset + k];
                z_tilde_sum += w_iz[k * hidden_size] * x[input_offset + k];
                n_tilde_sum += w_in[k * hidden_size] * x[input_offset + k];
            }

            // W_hr @ h_{t-1}
            for (int k = 0; k < hidden_size; ++k) {
                r_tilde_sum += w_hr[k * hidden_size] * h_prev[prev_hidden_offset + k];
                z_tilde_sum += w_hz[k * hidden_size] * h_prev[prev_hidden_offset + k];
                n_tilde_sum += w_hn[k * hidden_size] * h_prev[prev_hidden_offset + k];
            }

            float r_tilde = sigmoid(r_tilde_sum);
            float z_tilde = sigmoid(z_tilde_sum);
            float n_tilde = tanhf(n_tilde_sum);

            float r_t = r_tilde;
            float z_t = z_tilde;
            float n_t = r_t * n_tilde + (1.0f - r_t) * h_prev[prev_hidden_offset];

            h_next[hidden_offset] = n_t;
        }
    }
}

torch::Tensor gru_hidden_hip(
    torch::Tensor x,
    torch::Tensor h0,
    torch::Tensor w_ir, torch::Tensor w_iz, torch::Tensor w_in,
    torch::Tensor w_hr, torch::Tensor w_hz, torch::Tensor w_hn) {

    auto seq_len = x.size(0);
    auto batch_size = x.size(1);
    auto input_size = x.size(2);
    auto hidden_size = h0.size(2);

    auto h_next = torch::empty({seq_len, batch_size, hidden_size}, x.options());

    const int block_size = 256;
    const int num_blocks = batch_size;

    gru_hidden_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        h0.data_ptr<float>(),
        h_next.data_ptr<float>(),
        w_ir.data_ptr<float>(), w_iz.data_ptr<float>(), w_in.data_ptr<float>(),
        w_hr.data_ptr<float>(), w_hz.data_ptr<float>(), w_hn.data_ptr<float>(),
        seq_len, batch_size, input_size, hidden_size
    );

    return h_next;
}
"""

gru_hidden = load_inline(
    name="gru_hidden",
    cpp_sources=gru_hidden_cpp_source,
    functions=["gru_hidden_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, bias=True, batch_first=False):
        super(ModelNew, self).__init__()
        
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.batch_first = batch_first

        self.gru_cells = nn.ModuleList()
        for _ in range(num_layers):
            self.gru_cells.append(nn.GRUCell(input_size, hidden_size, bias))
            input_size = hidden_size

        self.gru_hidden = gru_hidden

    def forward(self, x, h0):
        if self.batch_first:
            x = x.permute(1, 0, 2)  # (batch, seq, feature) -> (seq, batch, feature)

        h_next = h0
        for layer_idx, gru_cell in enumerate(self.gru_cells):
            current_x = x if layer_idx == 0 else h_next
            current_h0 = h0[layer_idx].unsqueeze(0).repeat(x.size(0), 1, 1)

            # Extract weights for the current layer
            w_ir = gru_cell.weight_ih_l0[:self.hidden_size]
            w_iz = gru_cell.weight_ih_l0[self.hidden_size:2*self.hidden_size]
            w_in = gru_cell.weight_ih_l0[2*self.hidden_size:]
            w_hr = gru_cell.weight_hh_l0[:self.hidden_size]
            w_hz = gru_cell.weight_hh_l0[self.hidden_size:2*self.hidden_size]
            w_hn = gru_cell.weight_hh_l0[2*self.hidden_size:]

            h_next = self.gru_hidden.gru_hidden_hip(current_x, current_h0, w_ir, w_iz, w_in, w_hr, w_hz, w_hn)

        if self.batch_first:
            h_next = h_next.permute(1, 0, 2)  # (seq, batch, feature) -> (batch, seq, feature)

        return h_next[-1]