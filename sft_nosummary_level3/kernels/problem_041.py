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
#include <cmath>

__device__ float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ float tanh_f(float x) {
    return tanhf(x);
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

    float W_ir[3 * hidden_size], W_hr[3 * hidden_size], b_ir[3 * hidden_size], b_hr[3 * hidden_size];
    int weight_offset = current_layer_dir_idx * (input_size * 3 * hidden_size + hidden_size * 3 * hidden_size + 3 * hidden_size + 3 * hidden_size);

    // Load weights and biases for the current layer and direction
    for (int i = 0; i < 3 * hidden_size; ++i) {
        W_ir[i] = x[weight_offset + i];
        W_hr[i] = x[weight_offset + 3 * hidden_size + i];
        b_ir[i] = x[weight_offset + 2 * 3 * hidden_size + i];
        b_hr[i] = x[weight_offset + 3 * hidden_size + 2 * 3 * hidden_size + i];
    }

    float current_h = h0[current_layer_dir_idx * batch_size + batch_idx];

    for (int t = 0; t < seq_len; ++t) {
        int time_idx = input_offset + t * step;
        int input_data_offset = time_idx * batch_size * input_size + batch_idx * input_size;

        float x_t[input_size];
        for (int i = 0; i < input_size; ++i) {
            x_t[i] = x[input_data_offset + i];
        }

        float z_t[hidden_size], r_t[hidden_size], n_t[hidden_size];
        float Whr[hidden_size];

        // Calculate Whr
        for (int i = 0; i < hidden_size; ++i) {
            Whr[i] = current_h * W_hr[i];
        }

        // Calculate z_t
        for (int i = 0; i < hidden_size; ++i) {
            z_t[i] = sigmoid(W_ir[i] * x_t[i] + b_ir[i] + Whr[i]);
        }

        // Calculate r_t
        for (int i = 0; i < hidden_size; ++i) {
            r_t[i] = sigmoid(W_ir[i + hidden_size] * x_t[i] + b_ir[i + hidden_size] + Whr[i + hidden_size]);
        }

        // Calculate n_t
        for (int i = 0; i < hidden_size; ++i) {
            n_t[i] = tanh_f(W_ir[i + 2 * hidden_size] * x_t[i] + b_ir[i + 2 * hidden_size] + r_t[i] * Whr[i + 2 * hidden_size]);
        }

        // Update current_h
        for (int i = 0; i < hidden_size; ++i) {
            current_h = (1.0f - z_t[i]) * n_t[i] + z_t[i] * current_h;
        }

        // Store output
        int output_offset = time_idx * batch_size * total_layers_dirs * hidden_size +
                            batch_idx * total_layers_dirs * hidden_size +
                            current_layer_dir_idx * hidden_size;
        for (int i = 0; i < hidden_size; ++i) {
            output[output_offset + i] = current_h;
        }
    }

    // Store final hidden state
    hn[current_layer_dir_idx * batch_size + batch_idx] = current_h;
}

torch::Tensor gru_bidirectional_hip(torch::Tensor x, torch::Tensor h0) {
    // Input validation
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(h0.is_cuda(), "Hidden state tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(h0.is_floating_point(), "Hidden state tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(h0.dtype() == torch::kFloat32, "Hidden state tensor must be float32");

    // Get dimensions from input tensors
    int seq_len = x.size(0);
    int batch_size = x.size(1);
    int input_size = x.size(2);
    int hidden_size = h0.size(2);
    int num_layers = h0.size(0) / 2;

    // Create output tensors
    auto output = torch::empty({seq_len, batch_size, num_layers * 2 * hidden_size}, x.options());
    auto hn = torch::empty({num_layers * 2, batch_size, hidden_size}, h0.options());

    // Launch the HIP kernel
    const int block_size = 256; // A common block size, adjust for optimal performance
    dim3 grid(num_layers, 2, batch_size); // (num_layers, num_directions, batch_size)
    hipLaunchKernelGGL(gru_forward_kernel,
                       grid,
                       block_size,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       x.data_ptr<float>(),
                       h0.data_ptr<float>(),
                       output.data_ptr<float>(),
                       hn.data_ptr<float>(),
                       seq_len,
                       batch_size,
                       input_size,
                       hidden_size,
                       num_layers);

    return output;
}
"""

gru_bidirectional = load_inline(
    name="gru_bidirectional",
    cpp_sources=gru_bidirectional_cpp_source,
    functions=["gru_bidirectional_hip"],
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
        
        # Initialize weights and biases for the GRU
        # These weights are typically learned during training, but for this example, we'll initialize them randomly
        # The weights and biases are stored in a single tensor for simplicity in the HIP kernel
        self.weight_ih_l0 = nn.Parameter(torch.randn(3 * hidden_size, input_size))
        self.weight_hh_l0 = nn.Parameter(torch.randn(3 * hidden_size, hidden_size))
        self.bias_ih_l0 = nn.Parameter(torch.randn(3 * hidden_size))
        self.bias_hh_l0 = nn.Parameter(torch.randn(3 * hidden_size))

        # For bidirectional, we need weights for both directions
        self.weight_ih_l0_reverse = nn.Parameter(torch.randn(3 * hidden_size, input_size))
        self.weight_hh_l0_reverse = nn.Parameter(torch.randn(3 * hidden_size, hidden_size))
        self.bias_ih_l0_reverse = nn.Parameter(torch.randn(3 * hidden_size))
        self.bias_hh_l0_reverse = nn.Parameter(torch.randn(3 * hidden_size))

        # Concatenate all weights and biases into a single tensor for the HIP kernel
        # This tensor will be passed as the first argument to the kernel
        self.all_weights = nn.ParameterList([
            self.weight_ih_l0, self.weight_hh_l0, self.bias_ih_l0, self.bias_hh_l0,
            self.weight_ih_l0_reverse, self.weight_hh_l0_reverse, self.bias_ih_l0_reverse, self.bias_hh_l0_reverse
        ])

        # Initialize hidden state
        self.h0 = nn.Parameter(torch.randn((num_layers * 2, batch_size, hidden_size)))

    def forward(self, x, h0):
        # Ensure inputs are on GPU
        if not x.is_cuda:
            x = x.cuda()
        if not h0.is_cuda:
            h0 = h0.cuda()

        # Call the custom HIP kernel
        output = gru_bidirectional.gru_bidirectional_hip(x, h0)
        return output