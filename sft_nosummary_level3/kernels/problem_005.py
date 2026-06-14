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

// Fused kernel for Convolution + ReLU activation
// This kernel performs a 2D convolution operation followed by a ReLU activation.
// It assumes NCHW format for input and output tensors.
__global__ void conv_relu_kernel(const float* input, const float* weight, float* output,
                                 int N, int C_in, int H_in, int W_in,
                                 int C_out, int K, int S, int P) {
    // Each thread computes one output element
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S;

    if (n_idx < total_output_elements) {
        // Decompose n_idx into N, C_out, H_out, W_out indices
        int w_out = n_idx % ((W_in - K + 2 * P) / S);
        int h_out = (n_idx / ((W_in - K + 2 * P) / S)) % ((H_in - K + 2 * P) / S);
        int c_out = (n_idx / (((H_in - K + 2 * P) / S) * ((W_in - K + 2 * P) / S))) % C_out;
        int n = n_idx / (C_out * ((H_in - K + 2 * P) / S) * ((W_in - K + 2 * P) / S));

        float sum = 0.0f;
        // Perform convolution for output[n, c_out, h_out, w_out]
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int k_h = 0; k_h < K; ++k_h) {
                for (int k_w = 0; k_w < K; ++k_w) {
                    int h_in = h_out * S + k_h - P;
                    int w_in = w_out * S + k_w - P;

                    // Check bounds for input (padding is handled implicitly by not reading out-of-bounds)
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        sum += input[n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in] *
                               weight[c_out * C_in * K * K + c_in * K * K + k_h * K + k_w];
                    }
                }
            }
        }

        // Apply ReLU activation (max(0, sum))
        output[n * C_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S +
               c_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S +
               h_out * (W_in - K + 2 * P) / S + w_out] = fmaxf(0.0f, sum);
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor conv_relu_hip(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel (K x K)

    // Calculate output dimensions based on PyTorch's Conv2d formula
    int H_out = (H_in - K + 2 * padding) / stride + 1;
    int W_out = (W_in - K + 2 * padding) / stride + 1;

    // Create output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    const int block_size = 256;
    const int num_blocks = (N * C_out * H_out * W_out + block_size - 1) / block_size;

    conv_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in,
        C_out, K, stride, padding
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
    def __init__(self, num_classes=1000):
        """
        :param num_classes: The number of output classes (default is 1000 for ImageNet)
        """
        super(ModelNew, self).__init__()
        
        # Store the loaded inline extension for use in forward pass
        self.conv_relu = conv_relu
        
        # First convolutional layer (fused with ReLU)
        self.conv1_weight = nn.Parameter(torch.randn(96, 3, 11, 11))
        self.conv1_stride = 4
        self.conv1_padding = 2
        
        # MaxPool2d remains native for now
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Second convolutional layer (fused with ReLU)
        self.conv2_weight = nn.Parameter(torch.randn(256, 96, 5, 5))
        self.conv2_stride = 2
        self.conv2_padding = 2
        
        # MaxPool2d remains native for now
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Third convolutional layer (fused with ReLU)
        self.conv3_weight = nn.Parameter(torch.randn(384, 256, 3, 3))
        self.conv3_stride = 1
        self.conv3_padding = 1
        
        # Fourth convolutional layer (fused with ReLU)
        self.conv4_weight = nn.Parameter(torch.randn(384, 384, 3, 3))
        self.conv4_stride = 1
        self.conv4_padding = 1
        
        # Fifth convolutional layer (fused with ReLU)
        self.conv5_weight = nn.Parameter(torch.randn(256, 384, 3, 3))
        self.conv5_stride = 1
        self.conv5_padding = 1
        
        # MaxPool2d remains native for now
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Fully connected layers (ReLU activations remain native for now)
        self.fc1 = nn.Linear(in_features=256 * 6 * 6, out_features=4096)
        self.dropout1 = nn.Dropout(p=0.0)
        
        self.fc2 = nn.Linear(in_features=4096, out_features=4096)
        self.dropout2 = nn.Dropout(p=0.0)
        
        self.fc3 = nn.Linear(in_features=4096, out_features=num_classes)

    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, 3, 224, 224)
        :return: The output tensor, shape (batch_size, num_classes)
        """
        # Fused Conv2d + ReLU for the first layer
        x = self.conv_relu.conv_relu_hip(x, self.conv1_weight, self.conv1_stride, self.conv1_padding)
        x = self.maxpool1(x)
        
        # Fused Conv2d + ReLU for the second layer
        x = self.conv_relu.conv_relu_hip(x, self.conv2_weight, self.conv2_stride, self.conv2_padding)
        x = self.maxpool2(x)
        
        # Fused Conv2d + ReLU for the third layer
        x = self.conv_relu.conv_relu_hip(x, self.conv3_weight, self.conv3_stride, self.conv3_padding)
        
        # Fused Conv2d + ReLU for the fourth layer
        x = self.conv_relu.conv_relu_hip(x, self.conv4_weight, self.conv4_stride, self.conv4_padding)
        
        # Fused Conv2d + ReLU for the fifth layer
        x = self.conv_relu.conv_relu_hip(x, self.conv5_weight, self.conv5_stride, self.conv5_padding)
        x = self.maxpool3(x)
        
        x = torch.flatten(x, 1)
        
        x = self.fc1(x)
        x = F.relu(x, inplace=True) # Using native ReLU for fc1
        x = self.dropout1(x)
        
        x = self.fc2(x)
        x = F.relu(x, inplace=True) # Using native ReLU for fc2
        x = self.dropout2(x)
        
        x = self.fc3(x)
        
        return x