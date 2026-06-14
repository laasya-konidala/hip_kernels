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
    const float* x, const float* h0, float* output,
    int seq_len, int batch_size, int input_size, int hidden_size, int output_size,
    const float* i2h_weight, const float* i2h_bias,
    const float* h2o_weight, const float* h2o_bias) {

    int t_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (t_idx < seq_len) {
        float* current_hidden = h0; // Start with initial hidden state for each batch

        for (int b = 0; b < batch_size; ++b) {
            // Calculate the combined input for time t and batch b
            // combined[b] = x[t][b] || current_hidden[b]
            int combined_offset = t_idx * batch_size * (input_size + hidden_size) + b * (input_size + hidden_size);
            int x_offset = t_idx * batch_size * input_size + b * input_size;
            int current_hidden_offset = b * hidden_size;

            float* combined = (float*)malloc((input_size + hidden_size) * sizeof(float));
            if (!combined) {
                printf("Memory allocation failed for combined\\n");
                return;
            }

            // Copy x[t][b] to combined
            hipMemcpy(&combined[0], &x[x_offset], input_size * sizeof(float), hipMemcpyDeviceToHost);
            // Copy current_hidden[b] to combined
            hipMemcpy(&combined[input_size], &current_hidden[current_hidden_offset], hidden_size * sizeof(float), hipMemcpyDeviceToHost);

            // Perform matrix multiplication for input to hidden (i2h)
            // hidden_next = tanh(i2h(combined))
            float* hidden_next = (float*)malloc(hidden_size * sizeof(float));
            if (!hidden_next) {
                printf("Memory allocation failed for hidden_next\\n");
                return;
            }

            #pragma unroll
            for (int i = 0; i < hidden_size; ++i) {
                float sum = i2h_bias[i];
                #pragma unroll
                for (int j = 0; j < input_size + hidden_size; ++j) {
                    sum += combined[j] * i2h_weight[i * (input_size + hidden_size) + j];
                }
                hidden_next[i] = tanhf(sum); // Tanh activation
            }

            // Perform matrix multiplication for hidden to output (h2o)
            // output[t][b] = h2o(hidden_next)
            int output_offset = t_idx * batch_size * output_size + b * output_size;

            #pragma unroll
            for (int i = 0; i < output_size; ++i) {
                float sum = h2o_bias[i];
                #pragma unroll
                for (int j = 0; j < hidden_size; ++j) {
                    sum += hidden_next[j] * h2o_weight[i * hidden_size + j];
                }
                output[output_offset + i] = sum;
            }

            // Update current_hidden for the next iteration
            current_hidden = hidden_next;

            free(combined);
            free(hidden_next);
        }
    }
}

torch::Tensor vanilla_rnn_hip(
    torch::Tensor x, torch::Tensor h0,
    torch::Tensor i2h_weight, torch::Tensor i2h_bias,
    torch::Tensor h2o_weight, torch::Tensor h2o_bias) {

    auto seq_len = x.size(0);
    auto batch_size = x.size(1);
    auto input_size = x.size(2);
    auto hidden_size = h0.size(1);
    auto output_size = h2o_weight.size(0);

    auto output = torch::empty({seq_len, batch_size, output_size}, x.options());

    const int block_size = 256;
    const int num_blocks = seq_len;

    vanilla_rnn_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), h0.data_ptr<float>(), output.data_ptr<float>(),
        seq_len, batch_size, input_size, hidden_size, output_size,
        i2h_weight.data_ptr<float>(), i2h_bias.data_ptr<float>(),
        h2o_weight.data_ptr<float>(), h2o_bias.data_ptr<float>()
    );

    return output;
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

    def forward(self, x: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
        return self.vanilla_rnn.vanilla_rnn_hip(x, h0, self.i2h_weight, self.i2h_bias, self.h2o_weight, self.h2o_bias)