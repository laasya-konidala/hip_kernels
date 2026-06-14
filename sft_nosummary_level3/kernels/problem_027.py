import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void conv_relu_kernel(const float* input, const float* weight, float* output,
                                 int N, int C_in, int H_in, int W_in,
                                 int C_out, int H_out, int W_out,
                                 int kernel_size, int padding, int stride) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int h_out_start = threadIdx.x;
        int w_out_start = threadIdx.y;

        int thread_h_stride = blockDim.x;
        int thread_w_stride = blockDim.y;

        for (int h_out = h_out_start; h_out < H_out; h_out += thread_h_stride) {
            for (int w_out = w_out_start; w_out < W_out; w_out += thread_w_stride) {
                float sum = 0.0f;
                int h_in_start = h_out * stride - padding;
                int w_in_start = w_out * stride - padding;

                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    for (int kh = 0; kh < kernel_size; ++kh) {
                        for (int kw = 0; kw < kernel_size; ++kw) {
                            int h_in = h_in_start + kh;
                            int w_in = w_in_start + kw;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in_idx * H_in * W_in +
                                                h_in * W_in + w_in;
                                int weight_idx = c_out_idx * C_in * kernel_size * kernel_size +
                                                 c_in_idx * kernel_size * kernel_size +
                                                 kh * kernel_size + kw;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                int output_idx = n_idx * C_out * H_out * W_out +
                                  c_out_idx * H_out * W_out +
                                  h_out * W_out + w_out;
                output[output_idx] = fmaxf(0.0f, sum);
            }
        }
    }
}

torch::Tensor conv_relu_hip(torch::Tensor input, torch::Tensor weight,
                             int kernel_size, int padding, int stride) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    // int C_in_weight = weight.size(1); // Should match input channels
    // int kernel_size_weight = weight.size(2); // Should match kernel_size
    // int kernel_size_weight2 = weight.size(3); // Should match kernel_size

    int H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    int W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    // Create the output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 8; // Threads per block in X dimension
    const int block_size_y = 8; // Threads per block in Y dimension
    dim3 threads(block_size_x, block_size_y);
    dim3 blocks(N, C_out);

    // Launch the HIP kernel
    conv_relu_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, H_out, W_out,
        kernel_size, padding, stride
    );

    return output;
}
"""

conv_relu = load_inline(
    name="conv_relu",
    cpp_sources=conv_relu_cpp_source,
    functions=["conv_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_channels, stages, block_widths, output_classes):
        """
        :param input_channels: int, Number of input channels for the first layer
        :param stages: int, Number of stages in the RegNet architecture
        :param block_widths: List[int], Width (number of channels) for each block in the stages
        :param output_classes: int, Number of output classes for classification
        """
        super(ModelNew, self).__init__()
        self.stages = stages
        self.block_widths = block_widths
        
        layers = []
        current_channels = input_channels
        
        # Construct the stages with their respective blocks
        for i in range(stages):
            layers.append(self._make_stage(current_channels, block_widths[i]))
            current_channels = block_widths[i]
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Final fully connected layer for classification
        self.fc = nn.Linear(block_widths[-1], output_classes)
    
    def _make_stage(self, in_channels, out_channels):
        """
        Creates a simple block for each stage.
        :param in_channels: int, number of input channels
        :param out_channels: int, number of output channels
        :return: nn.Sequential block with convolutional layers
        """
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(), # This ReLU will be fused with the previous Conv2d
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
    
    def forward(self, x):
        """Forward pass through the RegNet model."""
        x = self.feature_extractor(x)
        x = torch.mean(x, dim=[2, 3])  # Global Average Pooling
        x = self.fc(x)
        return x