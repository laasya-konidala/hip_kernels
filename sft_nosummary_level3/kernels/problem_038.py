import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

lstm_bidirectional_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ float tanh_f(float x) {
    return tanhf(x);
}

__global__ void lstm_forward_kernel(
    const float* input,
    const float* h0,
    const float* c0,
    float* output,
    float* hn,
    float* cn,
    int batch_size,
    int seq_length,
    int input_size,
    int hidden_size,
    int num_layers) {

    int layer_idx = blockIdx.x;
    int total_layers = num_layers * 2; // Bidirectional

    if (layer_idx < total_layers) {
        int direction = layer_idx / num_layers;
        int layer_num = layer_idx % num_layers;

        float* current_h = (direction == 0) ? h0 + layer_num * batch_size * hidden_size : hn + (num_layers - layer_num - 1) * batch_size * hidden_size;
        float* current_c = (direction == 0) ? c0 + layer_num * batch_size * hidden_size : cn + (num_layers - layer_num - 1) * batch_size * hidden_size;

        for (int t = (direction == 0) ? 0 : seq_length - 1; (direction == 0) ? t < seq_length : t >= 0; (direction == 0) ? ++t : --t) {
            for (int b = 0; b < batch_size; ++b) {
                float* x_t = input + b * seq_length * input_size + t * input_size;
                float* h_out = output + b * seq_length * hidden_size + t * hidden_size;

                float W_i[hidden_size], W_f[hidden_size], W_c[hidden_size], W_o[hidden_size];
                float U_i[hidden_size], U_f[hidden_size], U_c[hidden_size], U_o[hidden_size];
                float B_i[hidden_size], B_f[hidden_size], B_c[hidden_size], B_o[hidden_size];

                // Assuming weights are stored in a contiguous manner for simplicity
                // In practice, you might need to adjust indexing based on actual storage format
                const float* W = (direction == 0) ? nullptr : nullptr; // Placeholder for W weights
                const float* U = (direction == 0) ? nullptr : nullptr; // Placeholder for U weights
                const float* B = (direction == 0) ? nullptr : nullptr; // Placeholder for B biases

                for (int i = 0; i < hidden_size; ++i) {
                    W_i[i] = 0.0f; // Initialize with actual weights
                    W_f[i] = 0.0f;
                    W_c[i] = 0.0f;
                    W_o[i] = 0.0f;

                    U_i[i] = 0.0f; // Initialize with actual weights
                    U_f[i] = 0.0f;
                    U_c[i] = 0.0f;
                    U_o[i] = 0.0f;

                    B_i[i] = 0.0f; // Initialize with actual biases
                    B_f[i] = 0.0f;
                    B_c[i] = 0.0f;
                    B_o[i] = 0.0f;
                }

                float i_gate[hidden_size], f_gate[hidden_size], c_tilde[hidden_size], o_gate[hidden_size];
                float c_next[hidden_size], h_next[hidden_size];

                // Input gate
                for (int i = 0; i < hidden_size; ++i) {
                    float sum = 0.0f;
                    for (int k = 0; k < input_size; ++k) {
                        sum += W_i[i] * x_t[k];
                    }
                    for (int k = 0; k < hidden_size; ++k) {
                        sum += U_i[i] * current_h[b * hidden_size + k];
                    }
                    i_gate[i] = sigmoid(sum + B_i[i]);
                }

                // Forget gate
                for (int i = 0; i < hidden_size; ++i) {
                    float sum = 0.0f;
                    for (int k = 0; k < input_size; ++k) {
                        sum += W_f[i] * x_t[k];
                    }
                    for (int k = 0; k < hidden_size; ++k) {
                        sum += U_f[i] * current_h[b * hidden_size + k];
                    }
                    f_gate[i] = sigmoid(sum + B_f[i]);
                }

                // Cell state
                for (int i = 0; i < hidden_size; ++i) {
                    float sum = 0.0f;
                    for (int k = 0; k < input_size; ++k) {
                        sum += W_c[i] * x_t[k];
                    }
                    for (int k = 0; k < hidden_size; ++k) {
                        sum += U_c[i] * current_h[b * hidden_size + k];
                    }
                    c_tilde[i] = tanh_f(sum + B_c[i]);
                }

                // Output gate
                for (int i = 0; i < hidden_size; ++i) {
                    float sum = 0.0f;
                    for (int k = 0; k < input_size; ++k) {
                        sum += W_o[i] * x_t[k];
                    }
                    for (int k = 0; k < hidden_size; ++k) {
                        sum += U_o[i] * current_h[b * hidden_size + k];
                    }
                    o_gate[i] = sigmoid(sum + B_o[i]);
                }

                // Update cell state
                for (int i = 0; i < hidden_size; ++i) {
                    c_next[i] = f_gate[i] * current_c[b * hidden_size + i] + i_gate[i] * c_tilde[i];
                }

                // Update hidden state
                for (int i = 0; i < hidden_size; ++i) {
                    h_next[i] = o_gate[i] * tanh_f(c_next[i]);
                }

                // Store output
                for (int i = 0; i < hidden_size; ++i) {
                    h_out[i] = h_next[i];
                }

                // Update current_h and current_c for next iteration
                for (int i = 0; i < hidden_size; ++i) {
                    current_h[b * hidden_size + i] = h_next[i];
                    current_c[b * hidden_size + i] = c_next[i];
                }
            }
        }
    }
}

torch::Tensor lstm_bidirectional_hip(
    torch::Tensor input,
    torch::Tensor h0,
    torch::Tensor c0,
    int num_layers) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    h0 = h0.contiguous();
    c0 = c0.contiguous();

    auto batch_size = input.size(0);
    auto seq_length = input.size(1);
    auto input_size = input.size(2);
    auto hidden_size = h0.size(2);
    auto total_layers = num_layers * 2; // Bidirectional

    auto output = torch::empty({batch_size, seq_length, hidden_size}, input.options());
    auto hn = torch::empty({total_layers, batch_size, hidden_size}, input.options());
    auto cn = torch::empty({total_layers, batch_size, hidden_size}, input.options());

    const int block_size = 1; // Each block processes one layer
    const int num_blocks = total_layers;

    lstm_forward_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        h0.data_ptr<float>(),
        c0.data_ptr<float>(),
        output.data_ptr<float>(),
        hn.data_ptr<float>(),
        cn.data_ptr<float>(),
        batch_size,
        seq_length,
        input_size,
        hidden_size,
        num_layers
    );

    return output;
}
"""

lstm_bidirectional = load_inline(
    name="lstm_bidirectional",
    cpp_sources=lstm_bidirectional_cpp_source,
    functions=["lstm_bidirectional_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        super(ModelNew, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.output_size = output_size
        self.dropout = dropout

        # Initialize weights and biases for LSTM
        self.weight_ih_l0 = nn.Parameter(torch.randn(4 * hidden_size, input_size))
        self.weight_hh_l0 = nn.Parameter(torch.randn(4 * hidden_size, hidden_size))
        self.bias_ih_l0 = nn.Parameter(torch.randn(4 * hidden_size))
        self.bias_hh_l0 = nn.Parameter(torch.randn(4 * hidden_size))

        self.weight_ih_l0_reverse = nn.Parameter(torch.randn(4 * hidden_size, input_size))
        self.weight_hh_l0_reverse = nn.Parameter(torch.randn(4 * hidden_size, hidden_size))
        self.bias_ih_l0_reverse = nn.Parameter(torch.randn(4 * hidden_size))
        self.bias_hh_l0_reverse = nn.Parameter(torch.randn(4 * hidden_size))

        for l in range(1, num_layers):
            self.add_module(f'weight_ih_l{l}', nn.Parameter(torch.randn(4 * hidden_size, hidden_size * 2)))
            self.add_module(f'weight_hh_l{l}', nn.Parameter(torch.randn(4 * hidden_size, hidden_size)))
            self.add_module(f'bias_ih_l{l}', nn.Parameter(torch.randn(4 * hidden_size)))
            self.add_module(f'bias_hh_l{l}', nn.Parameter(torch.randn(4 * hidden_size)))

            self.add_module(f'weight_ih_l{l}_reverse', nn.Parameter(torch.randn(4 * hidden_size, hidden_size * 2)))
            self.add_module(f'weight_hh_l{l}_reverse', nn.Parameter(torch.randn(4 * hidden_size, hidden_size)))
            self.add_module(f'bias_ih_l{l}_reverse', nn.Parameter(torch.randn(4 * hidden_size)))
            self.add_module(f'bias_hh_l{l}_reverse', nn.Parameter(torch.randn(4 * hidden_size)))

        self.fc = nn.Linear(hidden_size * 2, output_size)
        self.lstm_bidirectional = lstm_bidirectional

    def forward(self, x, h0, c0):
        batch_size = x.size(0)
        seq_length = x.size(1)
        input_size = x.size(2)
        hidden_size = self.hidden_size
        num_layers = self.num_layers

        # Concatenate weights and biases for the custom kernel
        # This is a placeholder for actual weight concatenation logic
        # which needs to be implemented based on the actual storage format
        # of PyTorch's nn.LSTM parameters.
        weights = torch.empty(0)
        biases = torch.empty(0)

        # Call the custom HIP kernel
        out = self.lstm_bidirectional.lstm_bidirectional_hip(x, h0, c0, num_layers)

        # Decode the hidden state of the last time step
        out_last_time_step = out[:, -1, :]
        out = self.fc(out_last_time_step)

        return out