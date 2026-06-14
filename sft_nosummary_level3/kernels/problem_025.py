import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

channel_shuffle_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void channel_shuffle_kernel(const float* in_ptr, float* out_ptr,
                                       int batch_size, int channels, int height, int width, int groups) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * channels * height * width;

    if (idx < total_elements) {
        int w = idx % width;
        int h = (idx / width) % height;
        int c = (idx / (width * height)) % channels;
        int b = idx / (channels * height * width);

        int channels_per_group = channels / groups;
        int group_idx = c / channels_per_group;
        int channel_within_group = c % channels_per_group;

        int new_c = channel_within_group * groups + group_idx;
        
        int input_idx = b * channels * height * width +
                        c * height * width +
                        h * width +
                        w;
        
        int output_idx = b * channels * height * width +
                         new_c * height * width +
                         h * width +
                         w;
        
        out_ptr[output_idx] = in_ptr[input_idx];
    }
}

torch::Tensor channel_shuffle_hip(torch::Tensor x, int groups) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    auto batch_size = x.size(0);
    auto channels = x.size(1);
    auto height = x.size(2);
    auto width = x.size(3);

    TORCH_CHECK(channels % groups == 0, "Channels must be divisible by groups for shuffling");

    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (batch_size * channels * height * width + block_size - 1) / block_size;

    channel_shuffle_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        channels,
        height,
        width,
        groups
    );

    return out;
}
"""

channel_shuffle = load_inline(
    name="channel_shuffle",
    cpp_sources=channel_shuffle_cpp_source,
    functions=["channel_shuffle_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, groups=3):
        super(ModelNew, self).__init__()
        
        # Ensure the output channels are divisible by groups
        assert out_channels % 4 == 0
        mid_channels = out_channels // 4
        
        # First 1x1 group convolution
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        
        # Depthwise 3x3 convolution
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size=3, stride=1, padding=1, groups=mid_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(mid_channels)
        
        # Second 1x1 group convolution
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size=1, stride=1, padding=0, groups=groups, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Shuffle operation
        self.shuffle = channel_shuffle
        
        # Shortcut connection if input and output channels are the same
        if in_channels == out_channels:
            self.shortcut = nn.Sequential()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.shuffle.channel_shuffle_hip(out, self.shuffle.groups)
        out = F.relu(self.bn3(self.conv3(out)))
        
        out += self.shortcut(x)
        return out