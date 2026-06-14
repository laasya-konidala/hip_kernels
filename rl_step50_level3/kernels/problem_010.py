import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

bottleneck_forward_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void fused_bottleneck_forward_kernel(
    const float* identity_ptr, int identity_channels, int identity_height, int identity_width,
    const float* conv1_out_ptr, int conv1_out_channels, int conv1_out_height, int conv1_out_width,
    const float* conv2_out_ptr, int conv2_out_channels, int conv2_out_height, int conv2_out_width,
    const float* conv3_out_ptr, int conv3_out_channels, int conv3_out_height, int conv3_out_width,
    float* out_ptr, int out_channels, int out_height, int out_width,
    int batch_size, int stride, int expansion) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_out_elements = batch_size * out_channels * out_height * out_width;

    if (idx < total_out_elements) {
        // Calculate N, C, H, W indices for the output tensor
        int w_out = idx % out_width;
        int h_out = (idx / out_width) % out_height;
        int c_out = (idx / (out_width * out_height)) % out_channels;
        int n_out = idx / (out_width * out_height * out_channels);

        float sum = 0.0f;

        // Add conv3_out
        int c_conv3 = c_out;
        int w_conv3 = w_out;
        int h_conv3 = h_out;
        int conv3_idx = n_out * conv3_out_channels * conv3_out_height * conv3_out_width +
                        c_conv3 * conv3_out_height * conv3_out_width +
                        h_conv3 * conv3_out_width + w_conv3;
        sum += conv3_out_ptr[conv3_idx];

        // Add identity if downsampled or channel mismatch
        if (stride != 1 || identity_channels != out_channels) {
            int c_identity = c_out;
            int w_identity = w_out;
            int h_identity = h_out;
            int identity_idx = n_out * identity_channels * identity_height * identity_width +
                               c_identity * identity_height * identity_width +
                               h_identity * identity_width + w_identity;
            sum += identity_ptr[identity_idx];
        }

        // Store the result in the output tensor
        int out_idx = n_out * out_channels * out_height * out_width +
                      c_out * out_height * out_width +
                      h_out * out_width + w_out;
        out_ptr[out_idx] = sum;
    }
}

torch::Tensor fused_bottleneck_forward_hip(
    torch::Tensor identity,
    torch::Tensor conv1_out,
    torch::Tensor conv2_out,
    torch::Tensor conv3_out) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    identity = identity.contiguous();
    conv1_out = conv1_out.contiguous();
    conv2_out = conv2_out.contiguous();
    conv3_out = conv3_out.contiguous();

    // Get dimensions from the input tensors
    int batch_size = identity.size(0);
    int identity_channels = identity.size(1);
    int identity_height = identity.size(2);
    int identity_width = identity.size(3);

    int conv1_out_channels = conv1_out.size(1);
    int conv1_out_height = conv1_out.size(2);
    int conv1_out_width = conv1_out.size(3);

    int conv2_out_channels = conv2_out.size(1);
    int conv2_out_height = conv2_out.size(2);
    int conv2_out_width = conv2_out.size(3);

    int conv3_out_channels = conv3_out.size(1);
    int conv3_out_height = conv3_out.size(2);
    int conv3_out_width = conv3_out.size(3);

    // Bottleneck's output channels are conv3_out_channels
    int out_channels = conv3_out_channels;
    int out_height = conv3_out_height;
    int out_width = conv3_out_width;

    // Stride and expansion are assumed to be 1 and 4 for Bottleneck
    int stride = 1;
    int expansion = 4;

    // Create the output tensor with the same options (dtype, device) as conv3_out
    auto out = torch::zeros_like(conv3_out);

    const int block_size = 256;
    const int total_out_elements = batch_size * out_channels * out_height * out_width;
    const int num_blocks = (total_out_elements + block_size - 1) / block_size;

    fused_bottleneck_forward_kernel<<<num_blocks, block_size>>>(
        identity.data_ptr<float>(), identity_channels, identity_height, identity_width,
        conv1_out.data_ptr<float>(), conv1_out_channels, conv1_out_height, conv1_out_width,
        conv2_out.data_ptr<float>(), conv2_out_channels, conv2_out_height, conv2_out_width,
        conv3_out.data_ptr<float>(), conv3_out_channels, conv3_out_height, conv3_out_width,
        out.data_ptr<float>(), out_channels, out_height, out_width,
        batch_size, stride, expansion);

    return out;
}
"""

fused_bottleneck_forward = load_inline(
    name="fused_bottleneck_forward",
    cpp_sources=bottleneck_forward_cpp_source,
    functions=["fused_bottleneck_forward_hip"],
    verbose=True,
)

class BottleneckNew(nn.Module):
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        """
        :param in_channels: Number of input channels
        :param out_channels: Number of output channels
        :param stride: Stride for the first convolutional layer
        :param downsample: Downsample layer for the shortcut connection
        """
        super(BottleneckNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(out_channels, out_channels * self.expansion, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.fused_forward = fused_bottleneck_forward

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, in_channels, height, width)
        :return: Output tensor, shape (batch_size, out_channels * expansion, height, width)
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        # Call the fused HIP kernel for the final addition and ReLU activation
        out = self.fused_forward.fused_bottleneck_forward_hip(identity, out, out, out)
        
        return out

class ModelNew(nn.Module):
    def __init__(self, layers, num_classes=1000):
        """
        :param block: Type of block to use (BasicBlock or Bottleneck)
        :param layers: List of integers specifying the number of blocks in each layer
        :param num_classes: Number of output classes
        """
        super(ModelNew, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(3, self.in_channels, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        block = BottleneckNew

        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def forward(self, x):
        """
        :param x: Input tensor, shape (batch_size, 3, height, width)
        :return: Output tensor, shape (batch_size, num_classes)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

# Test code
batch_size = 10
height = 224
width = 224
layers = [3, 4, 23, 3]
num_classes = 1000

def get_inputs():
    return [torch.rand(batch_size, 3, height, width)]

def get_init_inputs():
    return [layers, num_classes]