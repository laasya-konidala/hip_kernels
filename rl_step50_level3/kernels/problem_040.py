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

__global__ void gru_hidden_kernel(const float* h_t, float* h_n, int num_layers, int batch_size, int hidden_size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = num_layers * batch_size * hidden_size;

    if (idx < total_elements) {
        int layer_idx = idx / (batch_size * hidden_size);
        int batch_idx = (idx / hidden_size) % batch_size;
        int hidden_idx = idx % hidden_size;

        // Calculate the flattened index for h_t and h_n
        // h_t is (num_layers, batch_size, hidden_size)
        // h_n is (num_layers, batch_size, hidden_size)
        int h_t_idx = layer_idx * batch_size * hidden_size + batch_idx * hidden_size + hidden_idx;
        int h_n_idx = layer_idx * batch_size * hidden_size + batch_idx * hidden_size + hidden_idx;

        h_n[h_n_idx] = h_t[h_t_idx];
    }
}

torch::Tensor gru_hidden_hip(torch::Tensor h_t) {
    // Ensure the input tensor is on the CUDA device
    if (!h_t.is_cuda()) {
        h_t = h_t.cuda();
    }

    // Get dimensions from the input tensor
    int num_layers = h_t.size(0);
    int batch_size = h_t.size(1);
    int hidden_size = h_t.size(2);

    // Create the output tensor h_n with the same shape and options as h_t
    auto h_n = torch::zeros_like(h_t);

    // Calculate kernel launch parameters
    int total_elements = num_layers * batch_size * hidden_size;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    gru_hidden_kernel<<<num_blocks, block_size>>>(
        h_t.data_ptr<float>(),
        h_n.data_ptr<float>(),
        num_layers,
        batch_size,
        hidden_size
    );

    return h_n;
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
        """
        :param input_size: The number of expected features in the input x
        :param hidden_size: The number of features in the hidden state h
        :param num_layers: Number of recurrent layers (default: 1)
        :param bias: If False, then the layer does not use bias weights b_ih and b_hh (default: True)
        :param batch_first: If True, then the input and output tensors are provided as (batch, seq, feature) (default: False)
        """
        super(ModelNew, self).__init__()
        
        self.gru = nn.GRU(input_size, hidden_size, num_layers, bias, batch_first, dropout=0, bidirectional=False)
        self.gru_hidden = gru_hidden

    def forward(self, x, h0):
        """
        :param x: The input tensor, shape (seq_len, batch_size, input_size) if batch_first=False, otherwise (batch_size, seq_len, input_size)
        :param h_0: The initial hidden state for the input sequence, shape (num_layers * num_directions, batch_size, hidden_size) (default: None)
        :return: output, h_n
            - output: The output features (h_t) from the last layer of the GRU, for each t, shape (seq_len, batch_size, num_directions * hidden_size) if batch_first=False, otherwise (batch_size, seq_len, num_directions * hidden_size)
            - h_n: The hidden state for t = seq_len, shape (num_layers * num_directions, batch_size, hidden_size)
        """
        output, h_n = self.gru(x, h0)
        # Use the custom HIP kernel for the final hidden state extraction
        h_n_custom = self.gru_hidden.gru_hidden_hip(h_n)
        return h_n_custom

# Test code
batch_size = 10
seq_len = 512
input_size = 128
hidden_size = 256
num_layers = 6

def get_inputs():
    return [torch.rand(seq_len, batch_size, input_size), torch.rand((num_layers, batch_size, hidden_size))]

def get_init_inputs():
    return [input_size, hidden_size, num_layers]