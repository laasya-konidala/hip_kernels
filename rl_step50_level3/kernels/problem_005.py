import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused ReLU and MaxPool2d for a 3x3 kernel with stride 2
fused_relu_maxpool_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

// Fused kernel for ReLU activation followed by MaxPool2d with a 3x3 kernel and stride 2.
// This kernel takes an input tensor, applies ReLU to it, and then performs
// max pooling on the ReLU output with the specified parameters.
// Input tensor is assumed to be NCHW format.
__global__ void fused_relu_maxpool_kernel(const float* input, float* output,
                                         int N, int C, int H_in, int W_in,
                                         int H_out, int W_out) {
    // Calculate global flattened index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the output tensor
    int total_output_elements = N * C * H_out * W_out;

    if (idx < total_output_elements) {
        // Decompose flattened index to N, C, H_out, W_out coordinates
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / (W_out * H_out)) % C;
        int n = idx / (W_out * H_out * C);

        float max_val = -INFINITY; // Initialize with a very small float value

        // Calculate the starting indices in the input tensor for the current 3x3 pooling window
        // For MaxPool2d with stride 2, the window for output (h_out, w_out) starts at
        // (h_out * stride, w_out * stride) in the input.
        int h_start = h_out * 2;
        int w_start = w_out * 2;

        // Iterate over the 3x3 window in the input tensor
        for (int h_offset = 0; h_offset < 3; ++h_offset) {
            for (int w_offset = 0; w_offset < 3; ++w_offset) {
                int current_h = h_start + h_offset;
                int current_w = w_start + w_offset;

                // Check bounds to ensure we are within the input tensor
                if (current_h < H_in && current_w < W_in) {
                    // Calculate flattened index for the input element
                    int input_idx = n * C * H_in * W_in + c * H_in * W_in + current_h * W_in + current_w;
                    float val = input[input_idx];
                    // Apply ReLU (max(0, val)) and then compare with current max_val
                    max_val = fmaxf(0.0f, fmaxf(max_val, val));
                }
            }
        }
        // Store the maximum value found in the output tensor
        output[idx] = max_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_relu_maxpool_hip(torch::Tensor input) {
    // Ensure input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output dimensions for MaxPool2d with kernel_size=3, stride=2
    // Output height = floor((input_height - kernel_size) / stride) + 1
    // Output width = floor((input_width - kernel_size) / stride) + 1
    int H_out = (H_in - 3) / 2 + 1;
    int W_out = (W_in - 3) / 2 + 1;

    // Create an empty output tensor on the CUDA device with the calculated shape and data type
    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    // Get raw pointers to the tensor data
    const float* input_ptr = input.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    // Calculate the total number of elements in the output tensor
    int total_output_elements = N * C * H_out * W_out;

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_relu_maxpool_kernel<<<num_blocks, block_size>>>(
        input_ptr, output_ptr,
        N, C, H_in, W_in,
        H_out, W_out
    );

    return output;
}
"""

# Load the fused ReLU and MaxPool2d kernel
fused_relu_maxpool = load_inline(
    name="fused_relu_maxpool",
    cpp_sources=fused_relu_maxpool_cpp_source,
    functions=["fused_relu_maxpool_hip"],
    verbose=True,
)

# Define the HIP kernel for fused ReLU and Dropout for a dropout probability of 0.0
fused_relu_dropout_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

// Fused kernel for ReLU activation followed by Dropout.
// This kernel takes an input tensor, applies ReLU to it, and then performs
// dropout on the ReLU output with the specified parameters.
// Input tensor is assumed to be NCHW format.
// Dropout with p=0.0 is effectively a no-op, but this kernel still applies ReLU.
__global__ void fused_relu_dropout_kernel(const float* input, float* output,
                                         int N, int C, int H, int W,
                                         float dropout_prob) {
    // Calculate global flattened index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the tensor
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Decompose flattened index to N, C, H, W coordinates
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (W * H * C);

        // Calculate flattened index for the input element
        int input_idx = n * C * H * W + c * H * W + h * W + w;
        float val = input[input_idx];

        // Apply ReLU (max(0, val))
        val = fmaxf(0.0f, val);

        // For dropout_prob = 0.0, the element is always kept.
        // The condition (rand_val > dropout_prob) will always be true.
        // float rand_val = static_cast<float>(rand()) / static_cast<float>(RAND_MAX);
        // if (rand_val > dropout_prob) {
            output[idx] = val;
        // } else {
        //     output[idx] = 0.0f;
        // }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_relu_dropout_hip(torch::Tensor input, float dropout_prob) {
    // Ensure input tensor is on the CUDA device and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor on the CUDA device with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // Get raw pointers to the tensor data
    const float* input_ptr = input.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    // Calculate the total number of elements in the tensor
    int total_elements = N * C * H * W;

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_relu_dropout_kernel<<<num_blocks, block_size>>>(
        input_ptr, output_ptr,
        N, C, H, W,
        dropout_prob
    );

    return output;
}
"""

# Load the fused ReLU and Dropout kernel
fused_relu_dropout = load_inline(
    name="fused_relu_dropout",
    cpp_sources=fused_relu_dropout_cpp_source,
    functions=["fused_relu_dropout_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        :param num_classes: The number of output classes (default is 1000 for ImageNet)
        """
        super(ModelNew, self).__init__()
        
        # First convolutional layer
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4, padding=2)
        self.relu1 = nn.ReLU(inplace=True)
        self.maxpool1 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Second convolutional layer
        self.conv2 = nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2)
        self.relu2 = nn.ReLU(inplace=True)
        self.maxpool2 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Third convolutional layer
        self.conv3 = nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU(inplace=True)
        
        # Fourth convolutional layer
        self.conv4 = nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1)
        self.relu4 = nn.ReLU(inplace=True)
        
        # Fifth convolutional layer
        self.conv5 = nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1)
        self.relu5 = nn.ReLU(inplace=True)
        self.maxpool3 = nn.MaxPool2d(kernel_size=3, stride=2)
        
        # Fully connected layers
        self.fc1 = nn.Linear(in_features=256 * 6 * 6, out_features=4096)
        self.relu6 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(p=0.0)
        
        self.fc2 = nn.Linear(in_features=4096, out_features=4096)
        self.relu7 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(p=0.0)
        
        self.fc3 = nn.Linear(in_features=4096, out_features=num_classes)
    
    def forward(self, x):
        """
        :param x: The input tensor, shape (batch_size, 3, 224, 224)
        :return: The output tensor, shape (batch_size, num_classes)
        """
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.maxpool1(x)
        
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.maxpool2(x)
        
        x = self.conv3(x)
        x = self.relu3(x)
        
        x = self.conv4(x)
        x = self.relu4(x)
        
        x = self.conv5(x)
        x = self.relu5(x)
        x = self.maxpool3(x)
        
        x = torch.flatten(x, 1)
        
        x = self.fc1(x)
        x = self.relu6(x)
        # x = self.dropout1(x)
        x = fused_relu_dropout.fused_relu_dropout_hip(x, 0.0)
        
        x = self.fc2(x)
        x = self.relu7(x)
        # x = self.dropout2(x)
        x = fused_relu_dropout.fused_relu_dropout_hip(x, 0.0)
        
        x = self.fc3(x)
        
        return x

# Test code
batch_size = 1024
num_classes = 1000

def get_inputs():
    return [torch.rand(batch_size, 3, 224, 224)]

def get_init_inputs():
    return [num_classes]