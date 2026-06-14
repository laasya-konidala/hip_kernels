import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

concatenate_channels_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void concatenate_channels_kernel(const float* expand1x1_out_ptr, const float* expand3x3_out_ptr, float* out_ptr,
                                           int B, int C1, int C2, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * (C1 + C2) * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = b * (C*H*W) + c * (H*W) + h * W + w
        // So, c = (idx / (H*W)) % C
        int c_idx = (idx / (H * W)) % (C1 + C2);

        // Determine which branch this channel belongs to and copy the data
        if (c_idx < C1) {
            // Belongs to expand1x1 branch
            // The corresponding channel index in the source tensor is c_idx
            int src_idx = idx;
            out_ptr[idx] = expand1x1_out_ptr[src_idx];
        } else {
            // Belongs to expand3x3 branch
            // The corresponding channel index in the source tensor is c_idx - C1
            int src_idx = idx - C1 * H * W;
            out_ptr[idx] = expand3x3_out_ptr[src_idx];
        }
    }
}

torch::Tensor concatenate_channels_hip(torch::Tensor expand1x1_out, torch::Tensor expand3x3_out) {
    // Get dimensions from the input tensors
    // expand1x1_out shape: (B, C1, H, W)
    // expand3x3_out shape: (B, C2, H, W)
    int B = expand1x1_out.size(0);
    int C1 = expand1x1_out.size(1);
    int C2 = expand3x3_out.size(1);
    int H = expand1x1_out.size(2);
    int W = expand1x1_out.size(3);

    // Create the output tensor with shape (B, C1+C2, H, W)
    auto out = torch::zeros({B, C1 + C2, H, W}, expand1x1_out.options());

    const int block_size = 256;
    const int total_elements = B * (C1 + C2) * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    concatenate_channels_kernel<<<num_blocks, block_size>>>(
        expand1x1_out.data_ptr<float>(),
        expand3x3_out.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C1, C2, H, W
    );

    return out;
}
"""

concatenate_channels = load_inline(
    name="concatenate_channels",
    cpp_sources=concatenate_channels_cpp_source,
    functions=["concatenate_channels_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        """
        :param in_channels: Number of input channels
        :param squeeze_channels: Number of output channels for the squeeze layer
        :param expand1x1_channels: Number of output channels for the 1x1 expand layer
        :param expand3x3_channels: Number of output channels for the 3x3 expand layer
        """
        super(ModelNew, self).__init__()
        
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        self.squeeze_activation = nn.ReLU(inplace=True)
        
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1)
        self.expand1x1_activation = nn.ReLU(inplace=True)
        
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1)
        self.expand3x3_activation = nn.ReLU(inplace=True)
        
        self.concatenate_channels = concatenate_channels

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, expand1x1_channels + expand3x3_channels, height, width)
        """
        x = self.squeeze_activation(self.squeeze(x))
        
        expand1x1_out = self.expand1x1_activation(self.expand1x1(x))
        expand3x3_out = self.expand3x3_activation(self.expand3x3(x))
        
        return self.concatenate_channels.concatenate_channels_hip(expand1x1_out, expand3x3_out)

# Test code
batch_size = 128
num_input_features = 3
num_output_features = 64
height, width = 256, 256
squeeze_channels = 6
expand1x1_channels = 64
expand3x3_channels = 64

def get_inputs():
    return [torch.rand(batch_size, num_input_features, height, width)]

def get_init_inputs():
    return [num_input_features, squeeze_channels, expand1x1_channels, expand3x3_channels]