import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gru_bidirectional_hidden_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__global__ void gru_forward_kernel(
    const float* x, const float* h0, float* output, float* hn,
    int seq_len, int batch_size, int input_size, int hidden_size, int num_layers) {

    int layer_idx = blockIdx.x;
    int dir_idx = blockIdx.y;
    int batch_idx = blockIdx.z;

    if (layer_idx >= num_layers || dir_idx >= 2 || batch_idx >= batch_size) {
        return;
    }

    int total_layers_dirs = num_layers * 2;
    int current_layer_dir_idx = layer_idx * 2 + dir_idx;

    int input_offset = dir_idx == 0 ? 0 : seq_len - 1;
    int step = dir_idx == 0 ? 1 : -1;

    float W_ir[3 * hidden_size], W_hr[3 * hidden_size], W_iz[3 * hidden_size], W_hz[3 * hidden_size];
    float b_ir[3 * hidden_size], b_hr[3 * hidden_size], b_iz[3 * hidden_size], b_hz[3 * hidden_size];

    // Load weights and biases for the current layer and direction
    int weight_offset = current_layer_dir_idx * (4 * hidden_size * (input_size + hidden_size) + 4 * hidden_size);
    for (int i = 0; i < 3 * hidden_size; ++i) {
        W_ir[i] = x[weight_offset + i];
        W_hr[i] = x[weight_offset + 3 * hidden_size + i];
        W_iz[i] = x[weight_offset + 6 * hidden_size + i];
        W_hz[i] = x[weight_offset + 9 * hidden_size + i];
        b_ir[i] = x[weight_offset + 12 * hidden_size + i];
        b_hr[i] = x[weight_offset + 15 * hidden_size + i];
        b_iz[i] = x[weight_offset + 18 * hidden_size + i];
        b_hz[i] = x[weight_offset + 21 * hidden_size + i];
    }

    float current_h[hidden_size];
    if (layer_idx == 0) {
        for (int i = 0; i < hidden_size; ++i) {
            current_h[i] = h0[dir_idx * num_layers * batch_size + batch_idx * num_layers + layer_idx][batch_idx][i];
        }
    } else {
        for (int i = 0; i < hidden_size; ++i) {
            current_h[i] = h0[(current_layer_dir_idx - 1) * batch_size + batch_idx][batch_idx][i];
        }
    }

    for (int t = 0; t < seq_len; ++t) {
        int time_idx = input_offset + t * step;
        float x_t[input_size];
        for (int i = 0; i < input_size; ++i) {
            x_t[i] = x[time_idx * batch_size * input_size + batch_idx * input_size + i];
        }

        float r_t[hidden_size], z_t[hidden_size], n_t[hidden_size];
        float r_t_sum[hidden_size] = {0}, z_t_sum[hidden_size] = {0}, n_t_sum[hidden_size] = {0};

        // Input gate
        for (int i = 0; i < hidden_size; ++i) {
            r_t_sum[i] = W_ir[i] * x_t[i];
            for (int j = 0; j < hidden_size; ++j) {
                r_t_sum[i] += W_hr[j] * current_h[j];
            }
            r_t_sum[i] += b_ir[i];
        }
        for (int i = 0; i < hidden_size; ++i) {
            r_t[i] = sigmoid(r_t_sum[i]);
        }

        // Update gate
        for (int i = 0; i < hidden_size; ++i) {
            z_t_sum[i] = W_iz[i] * x_t[i];
            for (int j = 0; j < hidden_size; ++j) {
                z_t_sum[i] += W_hz[j] * current_h[j];
            }
            z_t_sum[i] += b_iz[i];
        }
        for (int i = 0; i < hidden_size; ++i) {
            z_t[i] = sigmoid(z_t_sum[i]);
        }

        // New gate
        for (int i = 0; i < hidden_size; ++i) {
            n_t_sum[i] = W_ir[i + hidden_size] * x_t[i];
            for (int j = 0; j < hidden_size; ++j) {
                n_t_sum[i] += W_hr[j + hidden_size] * (r_t[j] * current_h[j]);
            }
            n_t_sum[i] += b_ir[i + hidden_size];
        }
        for (int i = 0; i < hidden_size; ++i) {
            n_t[i] = tanhf(n_t_sum[i]);
        }

        // Hidden state update
        for (int i = 0; i < hidden_size; ++i) {
            current_h[i] = (1.0f - z_t[i]) * n_t[i] + z_t[i] * current_h[i];
        }
    }

    for (int i = 0; i < hidden_size; ++i) {
        hn[current_layer_dir_idx * batch_size * hidden_size + batch_idx * hidden_size + i] = current_h[i];
    }
}

torch::Tensor gru_bidirectional_hidden_hip(torch::Tensor x, torch::Tensor h0) {
    // x: (seq_len, batch_size, input_size)
    // h0: (num_layers * num_directions, batch_size, hidden_size)
    auto seq_len = x.size(0);
    auto batch_size = x.size(1);
    auto input_size = x.size(2);
    auto hidden_size = h0.size(2);
    auto num_layers = h0.size(0) / 2;

    auto output = torch::empty({seq_len, batch_size, num_layers * 2 * hidden_size}, x.options());
    auto hn = torch::empty({num_layers * 2, batch_size, hidden_size}, h0.options());

    const int block_size_x = 1;
    const int block_size_y = 1;
    const int block_size_z = 1;
    const int grid_size_x = num_layers;
    const int grid_size_y = 2;
    const int grid_size_z = batch_size;

    dim3 threads(block_size_x, block_size_y, block_size_z);
    dim3 blocks(grid_size_x, grid_size_y, grid_size_z);

    gru_forward_kernel<<<blocks, threads>>>(
        x.data_ptr<float>(), h0.data_ptr<float>(), output.data_ptr<float>(), hn.data_ptr<float>(),
        seq_len, batch_size, input_size, hidden_size, num_layers
    );

    return hn;
}
"""

gru_bidirectional_hidden = load_inline(
    name="gru_bidirectional_hidden",
    cpp_sources=gru_bidirectional_hidden_cpp_source,
    functions=["gru_bidirectional_hidden_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, bias=True, batch_first=False):
        super(ModelNew, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bias = bias
        self.batch_first = batch_first
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, bias, batch_first, dropout=0, bidirectional=True)
        
        # Extract weights and biases from the nn.GRU module
        self.weights_and_biases = []
        for name, param in self.gru.named_parameters():
            if 'weight' in name or 'bias' in name:
                self.weights_and_biases.append(param.clone().detach())

    def forward(self, x, h0):
        # Concatenate weights and biases into a single tensor for kernel input
        weights_and_biases_tensor = torch.cat(self.weights_and_biases, dim=0).cuda()

        # Call the custom HIP kernel
        return gru_bidirectional_hidden.gru_bidirectional_hidden_hip(x, h0)