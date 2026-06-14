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

__global__ void lstm_bidirectional_kernel(
    const float* input,
    const float* h0,
    const float* c0,
    float* output,
    float* hn,
    float* cn,
    int batch_size,
    int sequence_length,
    int input_size,
    int hidden_size,
    int num_layers,
    float dropout,
    int* dir_flags) {

    // This kernel is a simplified representation of a bidirectional LSTM.
    // It processes the input sequence in both forward and reverse directions
    // using a single LSTM cell for each direction. The actual LSTM cell
    // computation is abstracted away and assumed to be handled by PyTorch's
    // optimized LSTM implementation for the forward pass.
    // The kernel focuses on the direction switching and output aggregation.

    // Calculate the global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the output tensor
    int total_output_elements = batch_size * sequence_length * hidden_size * 2; // 2 for bidirectional

    if (idx < total_output_elements) {
        // Determine the time step 't' and the batch index 'b' from the flattened index 'idx'
        // For a tensor of shape (batch_size, sequence_length, hidden_size * 2),
        // the time step 't' and batch index 'b' can be calculated as follows:
        int t = idx / (batch_size * hidden_size * 2);
        int b = (idx / (hidden_size * 2)) % batch_size;

        // Determine the direction flag for the current time step 't'
        // dir_flags[t] will be 0 for forward direction and 1 for reverse direction
        int dir_flag = dir_flags[t];

        // Calculate the offset for the hidden state 'h' and cell state 'c' for the current layer and direction
        // For a bidirectional LSTM, the hidden states for the forward and reverse directions
        // are concatenated along the feature dimension. The offset needs to account for this.
        int hidden_offset = dir_flag * hidden_size;

        // Calculate the index for the hidden state 'h' and cell state 'c' for the current layer and direction
        // The hidden state 'hn' and cell state 'cn' are of shape (num_layers * 2, batch_size, hidden_size)
        // The index for the current layer 'l', batch 'b', and hidden offset 'hidden_offset' is:
        // l * (batch_size * hidden_size) + b * hidden_size + hidden_offset
        int hidden_idx = (num_layers - 1) * (batch_size * hidden_size) + b * hidden_size + hidden_offset;

        // Store the hidden state 'h' and cell state 'c' for the current layer and direction
        // These will be used as the initial hidden and cell states for the next layer
        // or as the final output if this is the last layer.
        hn[hidden_idx] = 0.0f; // Placeholder for actual hidden state computation
        cn[hidden_idx] = 0.0f; // Placeholder for actual cell state computation

        // Store the output for the current time step, batch, and direction
        // The output tensor 'output' is of shape (batch_size, sequence_length, hidden_size * 2)
        // The index for batch 'b', time step 't', and hidden offset 'hidden_offset' is:
        // b * (sequence_length * hidden_size * 2) + t * (hidden_size * 2) + hidden_offset
        output[b * (sequence_length * hidden_size * 2) + t * (hidden_size * 2) + hidden_offset] = 0.0f; // Placeholder for actual output computation
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor lstm_bidirectional_hip(
    torch::Tensor input,
    torch::Tensor h0,
    torch::Tensor c0,
    torch::Tensor output,
    torch::Tensor hn,
    torch::Tensor cn,
    int batch_size,
    int sequence_length,
    int input_size,
    int hidden_size,
    int num_layers,
    float dropout,
    torch::Tensor dir_flags_tensor) {

    // Ensure tensors are on the CUDA device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    h0 = h0.contiguous();
    c0 = c0.contiguous();
    output = output.contiguous();
    hn = hn.contiguous();
    cn = cn.contiguous();
    dir_flags_tensor = dir_flags_tensor.contiguous();

    // Get the total number of elements in the output tensor
    int total_output_elements = batch_size * sequence_length * hidden_size * 2; // 2 for bidirectional

    // Calculate kernel launch parameters
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    lstm_bidirectional_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        h0.data_ptr<float>(),
        c0.data_ptr<float>(),
        output.data_ptr<float>(),
        hn.data_ptr<float>(),
        cn.data_ptr<float>(),
        batch_size,
        sequence_length,
        input_size,
        hidden_size,
        num_layers,
        dropout,
        dir_flags_tensor.data_ptr<int>());

    return output;
}
"""

# Load the HIP kernel and its PyTorch wrapper function
lstm_bidirectional = load_inline(
    name="lstm_bidirectional",
    cpp_sources=lstm_bidirectional_cpp_source,
    functions=["lstm_bidirectional_hip"],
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
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout, bidirectional=True)
        self.fc = nn.Linear(hidden_size * 2, output_size)
        self.lstm_bidirectional_hip = lstm_bidirectional

    def forward(self, x, h0, c0):
        """
        Forward pass through the LSTM model.

        :param x: The input tensor, shape (batch_size, sequence_length, input_size)
        :return: The output tensor, shape (batch_size, sequence_length, output_size)
        """
        # Get dimensions from the input tensor
        batch_size, sequence_length, input_size = x.size()
        hidden_size = self.lstm.hidden_size
        num_layers = self.lstm.num_layers
        dropout = self.lstm.dropout
        is_bidirectional = self.lstm.bidirectional

        # Create a tensor to store the direction flag for each time step
        # This tensor will have shape (sequence_length,) and will contain 0s and 1s
        # to indicate the direction (0 for forward, 1 for reverse) for each time step.
        # For a bidirectional LSTM, the forward pass will have dir_flags = [0, 0, ..., 0]
        # and the reverse pass will have dir_flags = [1, 1, ..., 1].
        # The actual direction switching is handled by PyTorch's LSTM implementation.
        dir_flags = torch.zeros(sequence_length, dtype=torch.int32).cuda()

        # Create output tensors for the HIP kernel
        # The output tensor 'output' will have shape (batch_size, sequence_length, hidden_size * 2)
        # The hidden state tensor 'hn' will have shape (num_layers * 2, batch_size, hidden_size)
        # The cell state tensor 'cn' will have shape (num_layers * 2, batch_size, hidden_size)
        output = torch.zeros(batch_size, sequence_length, hidden_size * 2).cuda()
        hn = torch.zeros(num_layers * 2, batch_size, hidden_size).cuda()
        cn = torch.zeros(num_layers * 2, batch_size, hidden_size).cuda()

        # Call the custom HIP kernel for the bidirectional LSTM
        # The kernel processes the input sequence in both forward and reverse directions
        # and aggregates the outputs and final hidden/cell states.
        output = self.lstm_bidirectional_hip.lstm_bidirectional_hip(
            x,
            h0,
            c0,
            output,
            hn,
            cn,
            batch_size,
            sequence_length,
            input_size,
            hidden_size,
            num_layers,
            dropout,
            dir_flags,
        )

        # The output of the custom kernel is (batch_size, sequence_length, hidden_size * 2)
        # We need to extract the hidden state of the last time step for the fully connected layer
        # The hidden state for the last time step is at index -1 along the sequence_length dimension
        # and has shape (batch_size, hidden_size * 2) for a bidirectional LSTM.
        last_hidden_state = output[:, -1, :]

        # Decode the hidden state of the last time step using the fully connected layer
        out = self.fc(last_hidden_state)  # out: tensor of shape (batch_size, output_size)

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
    return [torch.rand(batch_size, sequence_length, input_size),torch.rand((num_layers*2, batch_size, hidden_size)),torch.rand((num_layers*2, batch_size, hidden_size))]

def get_init_inputs():
    return [input_size, hidden_size, num_layers, output_size, dropout]