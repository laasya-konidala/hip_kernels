import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

vanilla_rnn_hidden_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void rnn_cell_kernel(
    const float* x_t,
    const float* h_prev,
    float* h_t,
    float* output_t,
    const float* i2h_weight,
    const float* h2o_weight,
    int batch_size,
    int input_size,
    int hidden_size,
    int output_size) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * hidden_size;

    if (idx < total_elements) {
        int batch_idx = idx / hidden_size;
        int hidden_idx = idx % hidden_size;

        // Calculate h_t for the current batch_idx and hidden_idx
        float sum_h = 0.0f;
        for (int k = 0; k < input_size + hidden_size; ++k) {
            int input_idx = batch_idx * (input_size + hidden_size) + k;
            int weight_idx = k * hidden_size + hidden_idx;
            sum_h += (k < input_size ? x_t[input_idx] : h_prev[input_idx - batch_size * input_size]) * i2h_weight[weight_idx];
        }
        h_t[idx] = tanhf(sum_h);

        // Calculate output_t for the current batch_idx
        float sum_output = 0.0f;
        for (int k = 0; k < hidden_size; ++k) {
            int weight_idx = k * output_size + hidden_idx;
            sum_output += h_t[batch_idx * hidden_size + k] * h2o_weight[weight_idx];
        }
        output_t[batch_idx * output_size + hidden_idx] = sum_output;
    }
}

torch::Tensor vanilla_rnn_hidden_hip(
    torch::Tensor x,
    torch::Tensor h0,
    torch::Tensor i2h_weight,
    torch::Tensor h2o_weight) {
    
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    h0 = h0.contiguous();
    i2h_weight = i2h_weight.contiguous();
    h2o_weight = h2o_weight.contiguous();

    // Get dimensions from the input tensors
    int seq_len = x.size(0);
    int batch_size = x.size(1);
    int input_size = x.size(2);
    int hidden_size = h0.size(1);
    int output_size = h2o_weight.size(1);

    // Create output tensors
    auto hidden = h0.to(x.device);
    auto outputs = torch::zeros({seq_len, batch_size, output_size}, x.options());

    const int block_size = 256;
    const int total_hidden_elements = batch_size * hidden_size;

    for (int t = 0; t < seq_len; ++t) {
        // Get current input slice (batch_size, input_size)
        auto x_t = x[t];

        // Allocate temporary tensors for kernel output
        auto h_t_temp = torch::zeros_like(hidden);
        auto output_t_temp = torch::zeros({batch_size, output_size}, x.options());

        // Calculate grid dimensions for the kernel launch
        int num_blocks = (total_hidden_elements + block_size - 1) / block_size;

        // Launch the HIP kernel
        rnn_cell_kernel<<<num_blocks, block_size>>>(
            x_t.data_ptr<float>(),
            hidden.data_ptr<float>(),
            h_t_temp.data_ptr<float>(),
            output_t_temp.data_ptr<float>(),
            i2h_weight.data_ptr<float>(),
            h2o_weight.data_ptr<float>(),
            batch_size,
            input_size,
            hidden_size,
            output_size);

        // Update hidden state and outputs
        hidden = h_t_temp;
        outputs[t] = output_t_temp;
    }

    return outputs;
}
"""

vanilla_rnn_hidden = load_inline(
    name="vanilla_rnn_hidden",
    cpp_sources=vanilla_rnn_hidden_cpp_source,
    functions=["vanilla_rnn_hidden_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initialize the Vanilla RNN model.

        :param input_size: The number of input features (int).
        :param hidden_size: The size of the hidden state (int).
        :param output_size: The number of output features (int).
        """
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        # Define the RNN cell components (input to hidden, hidden to hidden, and hidden to output)
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)  # Input to hidden
        self.h2o = nn.Linear(hidden_size, output_size)  # Hidden to output
        self.tanh = nn.Tanh()  # Activation function for hidden state

        # Store the custom HIP function
        self.vanilla_rnn_hidden = vanilla_rnn_hidden

    def forward(self, x: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the Vanilla RNN.

        :param x: Input tensor of shape (seq_len, batch_size, input_size)
        :param h0: Initial hidden state tensor of shape (batch_size, hidden_size)
        :return: Output tensor of shape (seq_len, batch_size, output_size)
        """
        # The custom HIP kernel expects the weights as separate arguments.
        # We need to extract the weights from the nn.Linear modules.
        i2h_weight = self.i2h.weight
        h2o_weight = self.h2o.weight

        # Call the custom HIP function
        return self.vanilla_rnn_hidden.vanilla_rnn_hidden_hip(x, h0, i2h_weight, h2o_weight)