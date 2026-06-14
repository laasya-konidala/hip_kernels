import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

lstm_hn_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void lstm_hn_kernel(const float* h_out, float* h_out_last, int batch_size, int hidden_size, int seq_length) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * hidden_size;

    if (idx < total_elements) {
        int batch_idx = idx / hidden_size;
        // The last time step for each batch is at (batch_idx * seq_length + seq_length - 1) * hidden_size + (idx % hidden_size)
        int last_time_step_offset = (batch_idx * seq_length + seq_length - 1) * hidden_size;
        h_out_last[idx] = h_out[last_time_step_offset + (idx % hidden_size)];
    }
}

torch::Tensor lstm_hn_hip(torch::Tensor h_out) {
    // h_out is of shape (batch_size, seq_length, hidden_size)
    int batch_size = h_out.size(0);
    int hidden_size = h_out.size(2);
    int seq_length = h_out.size(1);

    // Output tensor h_out_last will be (batch_size, hidden_size)
    auto h_out_last = torch::zeros({batch_size, hidden_size}, h_out.options());

    const int block_size = 256;
    const int num_blocks = (batch_size * hidden_size + block_size - 1) / block_size;

    lstm_hn_kernel<<<num_blocks, block_size>>>(
        h_out.data_ptr<float>(),
        h_out_last.data_ptr<float>(),
        batch_size,
        hidden_size,
        seq_length
    );

    return h_out_last;
}
"""

lstm_hn = load_inline(
    name="lstm_hn",
    cpp_sources=lstm_hn_cpp_source,
    functions=["lstm_hn_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size, dropout=0.0):
        """
        Initialize the LSTM model.

        :param input_size: The number of expected features in the input `x`
        :param hidden_size: The number of features in the hidden state `h`
        :param num_layers: Number of recurrent layers
        :param output_size: The number of output features
        :param dropout: If non-zero, introduces a Dropout layer on the outputs of each LSTM layer except the last layer, with dropout probability equal to `dropout`
        """
        super(ModelNew, self).__init__()
        # Initialize hidden state with random values
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout, bidirectional=False)
        self.fc = nn.Linear(hidden_size, output_size)
        self.lstm_hn = lstm_hn

    def forward(self, x, h0, c0):
        """
        Forward pass through the LSTM model.

        :param x: The input tensor, shape (batch_size, sequence_length, input_size)
        :return: The output tensor, shape (batch_size, sequence_length, output_size)
        """
        
        # Forward propagate LSTM
        out, state = self.lstm(x, (h0, c0))  # out: tensor of shape (batch_size, seq_length, hidden_size)
        
        # The original model decodes the hidden state of the last time step and then passes it through a linear layer.
        # We will replace the following two lines:
        # out = self.fc(out[:, -1, :])  # out: tensor of shape (batch_size, output_size)
        # return state[0]
        
        # with our custom kernel for extracting the hidden state of the last time step
        # and then pass it through the linear layer.
        h_out_last = self.lstm_hn.lstm_hn_hip(out)
        out = self.fc(h_out_last)
        
        return out

# Test code
batch_size = 10
sequence_length = 512
input_size = 128
hidden_size = 256
num_layers = 6
output_size = 10
dropout = 0.0

def get_inputs():
    return [torch.rand(batch_size, sequence_length, input_size),torch.rand((num_layers, batch_size, hidden_size)),torch.rand((num_layers, batch_size, hidden_size))]

def get_init_inputs():
    return [input_size, hidden_size, num_layers, output_size, dropout]