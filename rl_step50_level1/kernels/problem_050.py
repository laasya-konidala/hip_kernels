import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv2d_kernel(const float* input, const float* weight, float* output,
                              int N, int C_in, int H_in, int W_in,
                              int C_out, int K, int S, int P) {
    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out
        int w_out = idx % ((W_in - K + 2 * P) / S);
        int h_out = (idx / ((W_in - K + 2 * P) / S)) % ((H_in - K + 2 * P) / S);
        int c_out = (idx / ((W_in - K + 2 * P) / S * (H_in - K + 2 * P) / S) % C_out);
        int n = idx / (C_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S);

        float sum = 0.0f;
        // Loop over input channels
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Loop over kernel elements
            for (int k_h = 0; k_h < K; ++k_h) {
                for (int k_w = 0; k_w < K; ++k_w) {
                    // Calculate input spatial coordinates
                    int h_in = h_out * S + k_h - P;
                    int w_in = w_out * S + k_w - P;

                    // Check bounds for input
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        // Access input (N, C_in, H_in, W_in)
                        float input_val = input[n * C_in * H_in * W_in +
                                                 c_in * H_in * W_in +
                                                 h_in * W_in +
                                                 w_in];
                        // Access weight (C_out, C_in, K, K)
                        float weight_val = weight[c_out * C_in * K * K +
                                                  c_in * K * K +
                                                  k_h * K +
                                                  k_w];
                        sum += input_val * weight_val;
                    }
                }
            }
        }
        // Store result in output (N, C_out, H_out, W_out)
        output[idx] = sum;
    }
}

torch::Tensor conv2d_hip(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel (K, K)

    // Output dimensions calculation
    int H_out = (H_in - K + 2 * padding) / stride + 1;
    int W_out = (W_in - K + 2 * padding) / stride + 1;

    // Create output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Input data pointer
        weight.data_ptr<float>(),    // Weight data pointer
        output.data_ptr<float>(),    // Output data pointer
        N, C_in, H_in, W_in,         // Input dimensions
        C_out, K, stride, padding    // Output-related parameters
    );

    return output;
}
"""

conv2d_custom = load_inline(
    name="conv2d_custom",
    cpp_sources=conv2d_cpp_source,
    functions=["conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2).cuda()
        # Store the custom conv2d function
        self.custom_conv2d = conv2d_custom

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Extract parameters for the custom conv2d function
        weight = self.conv1.weight
        stride = self.conv1.stride[0] # Assuming square stride (S, S)
        padding = self.conv1.padding[0] # Assuming square padding (P, P)

        # Call the custom HIP kernel for convolution
        x = self.custom_conv2d.conv2d_hip(x, weight, stride, padding)
        return x

# Test code
batch_size = 256
num_classes = 1000

def get_inputs():
    return [torch.rand(batch_size, 3, 224, 224)]

def get_init_inputs():
    return [num_classes]