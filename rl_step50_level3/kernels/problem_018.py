import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for element-wise addition
elementwise_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// PyTorch wrapper for element-wise addition
torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise addition HIP kernel
elementwise_add = load_inline(
    name="elementwise_add",
    cpp_sources=elementwise_add_cpp_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise ReLU activation
elementwise_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void elementwise_relu_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = (in[idx] > 0.0f) ? in[idx] : 0.0f;
    }
}

// PyTorch wrapper for element-wise ReLU activation
torch::Tensor elementwise_relu_hip(torch::Tensor in) {
    auto size = in.numel();
    auto out = torch::zeros_like(in);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_relu_kernel<<<num_blocks, block_size>>>(in.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise ReLU HIP kernel
elementwise_relu = load_inline(
    name="elementwise_relu",
    cpp_sources=elementwise_relu_cpp_source,
    functions=["elementwise_relu_hip"],
    verbose=True,
)

# Define the HIP kernel for concatenation along the channel dimension (dim=1)
concatenate_channels_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void concatenate_channels_kernel(const float* expand1x1_out_ptr, const float* expand3x3_out_ptr, float* out_ptr,
                                           int B, int C1, int C2, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * (C1 + C2) * H * W;

    if (idx < total_elements) {
        // Calculate the global index for the output tensor
        int w_out = idx % W;
        int h_out = (idx / (W)) % H;
        int c_out = (idx / (W * H)) % (C1 + C2);
        int b_out = idx / ((C1 + C2) * H * W);

        // Calculate the corresponding index in the input tensors
        int w_in = w_out;
        int h_in = h_out;
        int b_in = b_out;

        // Determine which branch (expand1x1 or expand3x3) the current output channel belongs to
        if (c_out < C1) {
            // Belongs to expand1x1 branch
            int c_in = c_out;
            // Calculate the flattened index for the input tensor
            int input_idx = b_in * (C1 * H * W) + c_in * (H * W) + h_in * W + w_in;
            out_ptr[idx] = expand1x1_out_ptr[input_idx];
        } else {
            // Belongs to expand3x3 branch
            int c_in = c_out - C1;
            int input_idx = b_in * (C2 * H * W) + c_in * (H * W) + h_in * W + w_in;
            out_ptr[idx] = expand3x3_out_ptr[input_idx];
        }
    }
}

// PyTorch wrapper for concatenation along the channel dimension (dim=1)
torch::Tensor concatenate_channels_hip(torch::Tensor expand1x1_out, torch::Tensor expand3x3_out) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    expand1x1_out = expand1x1_out.contiguous();
    expand3x3_out = expand3x3_out.contiguous();

    // Get dimensions from the input tensors
    // All branches must have the same B, H, W
    int B = expand1x1_out.size(0);
    int C1 = expand1x1_out.size(1);
    int H = expand1x1_out.size(2);
    int W = expand1x1_out.size(3);

    int C2 = expand3x3_out.size(1);
    // Sanity check (optional but good practice): expand3x3_out should have same B, H, W
    if (B != expand3x3_out.size(0) || H != expand3x3_out.size(2) || W != expand3x3_out.size(3)) {
        AT_ERROR("Mismatched dimensions for expand3x3_out tensor!");
    }

    // Create the output tensor with the combined channel dimension
    auto out = torch::zeros({B, C1 + C2, H, W}, expand1x1_out.options());

    const int block_size = 256;
    const int total_elements = B * (C1 + C2) * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    concatenate_channels_kernel<<<num_blocks, block_size>>>(
        expand1x1_out.data_ptr<float>(),
        expand3x3_out.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C1, C2, H, W
    );

    return out;
}
"""

# Load the concatenate_channels HIP kernel
concatenate_channels = load_inline(
    name="concatenate_channels",
    cpp_sources=concatenate_channels_cpp_source,
    functions=["concatenate_channels_hip"],
    verbose=True,
)

class FireModuleNew(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        """
        :param in_channels: Number of input channels
        :param squeeze_channels: Number of output channels for the squeeze layer
        :param expand1x1_channels: Number of output channels for the 1x1 expand layer
        :param expand3x3_channels: Number of output channels for the 3x3 expand layer
        """
        super(FireModuleNew, self).__init__()
        
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        self.squeeze_activation = elementwise_relu.elementwise_relu_hip
        
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1)
        self.expand1x1_activation = elementwise_relu.elementwise_relu_hip
        
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1)
        self.expand3x3_activation = elementwise_relu.elementwise_relu_hip
        
        # Store the custom concatenation function
        self.concat_channels = concatenate_channels.concatenate_channels_hip

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, expand1x1_channels + expand3x3_channels, height, width)
        """
        x = self.squeeze_activation(self.squeeze(x))
        
        expand1x1_out = self.expand1x1_activation(self.expand1x1(x))
        expand3x3_out = self.expand3x3_activation(self.expand3x3(x))
        
        return self.concat_channels(expand1x1_out, expand3x3_out)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        :param num_classes: Number of output classes
        """
        super(ModelNew, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=7, stride=2),
            elementwise_relu.elementwise_relu_hip,
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModuleNew(96, 16, 64, 64),
            FireModuleNew(128, 16, 64, 64),
            FireModuleNew(128, 32, 128, 128),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModuleNew(256, 32, 128, 128),
            FireModuleNew(256, 48, 192, 192),
            FireModuleNew(384, 48, 192, 192),
            FireModuleNew(384, 64, 256, 256),
            nn.MaxPool2d(kernel_size=3, stride=2, ceil_mode=True),
            FireModuleNew(512, 64, 256, 256),
        )
        
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.0),
            nn.Conv2d(512, num_classes, kernel_size=1),
            elementwise_relu.elementwise_relu_hip,
            nn.AdaptiveAvgPool2d((1, 1))
        )
    
    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, 3, height, width)
        :return: Output tensor, shape (batch_size, num_classes)
        """
        x = self.features(x)
        x = self.classifier(x)
        return torch.flatten(x, 1)

# Test code
batch_size = 64
input_channels = 3
height = 512
width = 512
num_classes = 1000

def get_inputs():
    return [torch.rand(batch_size, input_channels, height, width)]

def get_init_inputs():
    return [num_classes]