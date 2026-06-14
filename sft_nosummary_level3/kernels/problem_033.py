import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

vanilla_rnn_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf

__global__ void vanilla_rnn_kernel(
    const float* x, const float* h_in, float* h_out, float* output,
    const float* i2h_weight, const float* i2h_bias,
    const float* h2o_weight, const float* h2o_bias,
    int batch_size, int input_size, int hidden_size, int output_size) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        // Load input and hidden state for the current batch item
        float input[input_size];
        float hidden_in[hidden_size];
        float hidden_out[hidden_size];
        float out[output_size];

        for (int i = 0; i < input_size; ++i) {
            input[i] = x[idx * input_size + i];
        }
        for (int i = 0; i < hidden_size; ++i) {
            hidden_in[i] = h_in[idx * hidden_size + i];
        }

        // Concatenate input and hidden state
        float combined[input_size + hidden_size];
        for (int i = 0; i < input_size; ++i) {
            combined[i] = input[i];
        }
        for (int i = 0; i < hidden_size; ++i) {
            combined[input_size + i] = hidden_in[i];
        }

        // Matrix multiplication for input to hidden (combined) to hidden (tanh activation)
        for (int i = 0; i < hidden_size; ++i) {
            hidden_out[i] = 0.0f;
            for (int j = 0; j < input_size + hidden_size; ++j) {
                hidden_out[i] += combined[j] * i2h_weight[j * hidden_size + i];
            }
            hidden_out[i] += i2h_bias[i];
            hidden_out[i] = tanhf(hidden_out[i]); // Tanh activation
        }

        // Matrix multiplication for hidden to output
        for (int i = 0; i < output_size; ++i) {
            out[i] = 0.0f;
            for (int j = 0; j < hidden_size; ++j) {
                out[i] += hidden_out[j] * h2o_weight[j * output_size + i];
            }
            out[i] += h2o_bias[i];
        }

        // Store results back to global memory
        for (int i = 0; i < hidden_size; ++i) {
            h_out[idx * hidden_size + i] = hidden_out[i];
        }
        for (int i = 0; i < output_size; ++i) {
            output[idx * output_size + i] = out[i];
        }
    }
}

std::vector<torch::Tensor> vanilla_rnn_hip(
    torch::Tensor x, torch::Tensor h_in,
    torch::Tensor i2h_weight, torch::Tensor i2h_bias,
    torch::Tensor h2o_weight, torch::Tensor h2o_bias) {
    
    auto batch_size = x.size(0);
    auto input_size = x.size(1);
    auto hidden_size = h_in.size(1);
    auto output_size = h2o_weight.size(1);

    auto h_out = torch::empty_like(h_in);
    auto output = torch::empty({batch_size, output_size}, x.options());

    const int block_size = 256;
    const int num_blocks = batch_size;

    vanilla_rnn_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), h_in.data_ptr<float>(), h_out.data_ptr<float>(), output.data_ptr<float>(),
        i2h_weight.data_ptr<float>(), i2h_bias.data_ptr<float>(),
        h2o_weight.data_ptr<float>(), h2o_bias.data_ptr<float>(),
        batch_size, input_size, hidden_size, output_size);

    return {output, h_out};
}
"""

vanilla_rnn = load_inline(
    name="vanilla_rnn",
    cpp_sources=vanilla_rnn_cpp_source,
    functions=["vanilla_rnn_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super(ModelNew, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        # Define the RNN cell components (input to hidden, hidden to hidden, and hidden to output)
        self.i2h = nn.Linear(input_size + hidden_size, hidden_size)  # Input to hidden
        self.h2o = nn.Linear(hidden_size, output_size)  # Hidden to output
        
        # Store weights and biases for the custom kernel
        self.i2h_weight = self.i2h.weight
        self.i2h_bias = self.i2h.bias
        self.h2o_weight = self.h2o.weight
        self.h2o_bias = self.h2o.bias
        
        self.vanilla_rnn = vanilla_rnn

    def forward(self, x: torch.Tensor, initial_hidden=None) -> torch.Tensor:
        if initial_hidden is not None:
            self.hidden.copy_(initial_hidden)
        self.hidden = self.hidden.to(x.device)
        
        # Call the custom HIP kernel
        output, self.hidden = self.vanilla_rnn.vanilla_rnn_hip(
            x, self.hidden,
            self.i2h_weight, self.i2h_bias,
            self.h2o_weight, self.h2o_bias
        )
        
        return output