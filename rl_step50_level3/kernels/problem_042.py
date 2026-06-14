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

__global__ void gru_bidirectional_hidden_kernel(
    const float* h_n_forward,
    const float* h_n_backward,
    float* h_n_combined,
    int num_layers,
    int batch_size,
    int hidden_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = num_layers * batch_size * hidden_size;

    if (idx < total_elements) {
        int layer_idx = idx / (batch_size * hidden_size);
        int batch_idx = (idx / hidden_size) % batch_size;
        int hidden_idx = idx % hidden_size;

        // Calculate the flattened index for the forward and backward hidden states
        int forward_idx = layer_idx * batch_size * hidden_size + batch_idx * hidden_size + hidden_idx;
        int backward_idx = (layer_idx * 2 + 1) * batch_size * hidden_size + batch_idx * hidden_size + hidden_idx;

        // Combine the forward and backward hidden states
        h_n_combined[idx] = h_n_forward[forward_idx] + h_n_backward[backward_idx];
    }
}

torch::Tensor gru_bidirectional_hidden_hip(
    torch::Tensor h_n_forward,
    torch::Tensor h_n_backward) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    h_n_forward = h_n_forward.contiguous();
    h_n_backward = h_n_backward.contiguous();

    // Get dimensions from the input tensors
    // h_n_forward and h_n_backward have shape (num_layers * 2, batch_size, hidden_size)
    int num_layers = h_n_forward.size(0) / 2; // num_layers * 2 for bidirectional
    int batch_size = h_n_forward.size(1);
    int hidden_size = h_n_forward.size(2);

    // Output tensor h_n_combined will have shape (num_layers, batch_size, hidden_size * 2)
    // The hidden dimension is doubled to accommodate both forward and backward states
    auto h_n_combined = torch::zeros({num_layers, batch_size, hidden_size * 2}, h_n_forward.options());

    const int block_size = 256;
    const int total_elements = num_layers * batch_size * hidden_size;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    gru_bidirectional_hidden_kernel<<<num_blocks, block_size>>>(
        h_n_forward.data_ptr<float>(),
        h_n_backward.data_ptr<float>(),
        h_n_combined.data_ptr<float>(),
        num_layers,
        batch_size,
        hidden_size);

    return h_n_combined;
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
        """
        :param input_size: The number of expected features in the input x
        :param hidden_size: The number of features in the hidden state h
        :param num_layers: Number of recurrent layers (default: 1)
        :param bias: If False, then the layer does not use bias weights b_ih and b_hh (default: True)
        :param batch_first: If True, then the input and output tensors are provided as (batch, seq, feature) (default: False)
        """
        super(ModelNew, self).__init__()
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, bias, batch_first, dropout=0, bidirectional=True)
        self.gru_bidirectional_hidden = gru_bidirectional_hidden

    def forward(self, x, h0):
        """
        :param x: The input tensor, shape (seq_len, batch_size, input_size) if batch_first=False, otherwise (batch_size, seq_len, input_size)
        :param h_0: The initial hidden state for the input sequence, shape (num_layers * num_directions, batch_size, hidden_size) (default: None)
        :return: output, h_n
            - output: The output features (h_t) from the last layer of the GRU, for each t, shape (seq_len, batch_size, num_directions * hidden_size) if batch_first=False, otherwise (batch_size, seq_len, num_directions * hidden_size)
            - h_n: The hidden state for t = seq_len, shape (num_layers * num_directions, batch_size, hidden_size)
        """
        output, h_n = self.gru(x, h0)
        
        # The GRU's h_n output for a bidirectional layer is (num_layers * 2, batch_size, hidden_size)
        # We need to process this to get the final hidden state as (num_layers, batch_size, hidden_size * 2)
        # where the hidden_size dimension is the concatenation of forward and backward states.
        # The custom HIP kernel handles this combination.
        h_n_combined = self.gru_bidirectional_hidden.gru_bidirectional_hidden_hip(h_n[0::2], h_n[1::2])
        
        return h_n_combined

# Test code
batch_size = 10
seq_len = 512
input_size = 128
hidden_size = 256
num_layers = 6

def get_inputs():
    return [torch.rand(seq_len, batch_size, input_size), torch.rand((num_layers*2, batch_size, hidden_size))]

def get_init_inputs():
    return [input_size, hidden_size, num_layers]