import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for ReLU activation
relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf

__global__ void relu_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(0.0f, in[idx]);
    }
}

torch::Tensor relu_hip(torch::Tensor input) {
    auto size = input.numel();
    auto out = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

relu_op = load_inline(
    name="relu",
    cpp_sources=relu_cpp_source,
    functions=["relu_hip"],
    verbose=True,
)

# Custom HIP kernel for BatchNorm2d forward pass
# This kernel performs the normalization and affine transformation
# It assumes the input tensor is NCHW format
batchnorm2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void batchnorm2d_kernel(
    const float* input, float* output,
    const float* weight, const float* bias,
    const float* running_mean, const float* running_var,
    float epsilon, int N, int C, int H, int W) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c = (idx / (H * W)) % C;
        int c_idx = (idx / (H * W)) % C;

        float current_val = input[idx];

        // BatchNorm formula: y = gamma * (x - mean) / sqrt(var + epsilon) + beta
        float normed_val = (current_val - running_mean[c_idx]) / sqrtf(running_var[c_idx] + epsilon);
        output[idx] = weight[c_idx] * normed_val + bias[c_idx];
    }
}

torch::Tensor batchnorm2d_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor bias,
    torch::Tensor running_mean, torch::Tensor running_var, float epsilon) {

    auto N = input.size(0);
    auto C = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto size = input.numel();
    auto out = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    batchnorm2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), out.data_ptr<float>(),
        weight.data_ptr<float>(), bias.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        epsilon, N, C, H, W);

    return out;
}
"""

batchnorm2d_op = load_inline(
    name="batchnorm2d",
    cpp_sources=batchnorm2d_cpp_source,
    functions=["batchnorm2d_hip"],
    verbose=True,
)

# Custom HIP kernel for AdaptiveAvgPool2d (1, 1)
# This kernel computes the global average pooling for each channel.
adaptive_avg_pool2d_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void adaptive_avg_pool2d_kernel(
    const float* input, float* output,
    int N, int C, int H_in, int W_in, int H_out, int W_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = N * C * H_out * W_out;

    if (idx < total_output_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H_out*W_out) + c * (H_out*W_out) + h_out * W_out + w_out
        // So, c = (idx / (H_out * W_out)) % C;
        int c_idx = (idx / (H_out * W_out)) % C;

        // Each thread calculates the sum for one channel's global average pooling
        float sum_val = 0.0f;
        for (int n = 0; n < N; ++n) {
            for (int h = 0; h < H_in; ++h) {
                for (int w = 0; w < W_in; ++w) {
                    int input_idx = n * C * H_in * W_in + c_idx * H_in * W_in + h * W_in + w;
                    sum_val += input[input_idx];
                }
            }
        }

        // Global average pooling result
        float avg_val = sum_val / (N * H_in * W_in);
        output[idx] = avg_val;
    }
}

torch::Tensor adaptive_avg_pool2d_hip(torch::Tensor input) {
    auto N = input.size(0);
    auto C = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto H_out = 1;
    auto W_out = 1;
    auto size = N * C * H_out * W_out;
    auto out = torch::empty({N, C, H_out, W_out}, input.options());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    adaptive_avg_pool2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), out.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out);

    return out;
}
"""

adaptive_avg_pool2d_op = load_inline(
    name="adaptive_avg_pool2d",
    cpp_sources=adaptive_avg_pool2d_cpp_source,
    functions=["adaptive_avg_pool2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        EfficientNetB0 architecture implementation in PyTorch with custom HIP kernels.

        :param num_classes: The number of output classes (default is 1000 for ImageNet).
        """
        super(ModelNew, self).__init__()
        
        # Store references to the custom HIP operations
        self.relu_op = relu_op
        self.batchnorm2d_op = batchnorm2d_op
        self.adaptive_avg_pool2d_op = adaptive_avg_pool2d_op
        
        # Initial convolutional layer
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # MBConv blocks
        self.blocks = nn.Sequential(
            # MBConv1 (32, 16, 1, 1)
            MBConv(32, 16, kernel_size=3, stride=1, expand_ratio=1),
            # MBConv6 (16, 24, 2, 6)
            MBConv(16, 24, kernel_size=3, stride=2, expand_ratio=6),
            # MBConv6 (24, 24, 1, 6)
            MBConv(24, 24, kernel_size=3, stride=1, expand_ratio=6),
            # MBConv6 (24, 40, 2, 6)
            MBConv(24, 40, kernel_size=5, stride=2, expand_ratio=6),
            # MBConv6 (40, 40, 1, 6)
            MBConv(40, 40, kernel_size=5, stride=1, expand_ratio=6),
            # MBConv6 (40, 80, 2, 6)
            MBConv(40, 80, kernel_size=3, stride=2, expand_ratio=6),
            # MBConv6 (80, 80, 1, 6)
            MBConv(80, 80, kernel_size=3, stride=1, expand_ratio=6),
            # MBConv6 (80, 112, 1, 6)
            MBConv(80, 112, kernel_size=5, stride=1, expand_ratio=6),
            # MBConv6 (112, 112, 1, 6)
            MBConv(112, 112, kernel_size=5, stride=1, expand_ratio=6),
            # MBConv6 (112, 192, 2, 6)
            MBConv(112, 192, kernel_size=5, stride=2, expand_ratio=6),
            # MBConv6 (192, 192, 1, 6)
            MBConv(192, 192, kernel_size=5, stride=1, expand_ratio=6),
            # MBConv6 (192, 192, 1, 6)
            MBConv(192, 192, kernel_size=5, stride=1, expand_ratio=6),
            # MBConv6 (192, 320, 1, 6)
            MBConv(192, 320, kernel_size=3, stride=1, expand_ratio=6)
        )
        
        # Final convolutional layer
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        
        # Fully connected layer
        self.fc = nn.Linear(1280, num_classes)
    
    def forward(self, x):
        """
        Forward pass of the EfficientNetB0 model with custom HIP kernels.

        :param x: The input tensor, shape (batch_size, 3, 224, 224)
        :return: The output tensor, shape (batch_size, num_classes)
        """
        # Custom ReLU activation for the first layer
        x = self.relu_op.relu_hip(self.bn1(x))
        x = self.blocks(x)
        
        # Custom ReLU activation for the final convolutional layer
        x = self.relu_op.relu_hip(self.bn2(self.conv2(x)))
        
        # Custom AdaptiveAvgPool2d (1, 1)
        x = self.adaptive_avg_pool2d_op.adaptive_avg_pool2d_hip(x)
        
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class MBConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        """
        MBConv block implementation.

        :param in_channels: Number of input channels.
        :param out_channels: Number of output channels.
        :param kernel_size: Kernel size for the depthwise convolution.
        :param stride: Stride for the depthwise convolution.
        :param expand_ratio: Expansion ratio for the intermediate channels.
        """
        super(MBConv, self).__init__()
        
        self.use_residual = (stride == 1 and in_channels == out_channels)
        hidden_dim = in_channels * expand_ratio
        
        if expand_ratio != 1:
            self.expand_conv = nn.Sequential(
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            )
        
        self.depthwise_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=kernel_size, stride=stride, padding=(kernel_size-1)//2, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        )
        
        self.project_conv = nn.Sequential(
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(out_channels)
        )
    
    def forward(self, x):
        """
        Forward pass of the MBConv block.

        :param x: The input tensor, shape (batch_size, in_channels, H, W)
        :return: The output tensor, shape (batch_size, out_channels, H\', W\')
        """
        identity = x
        
        if hasattr(self, 'expand_conv'):
            x = self.expand_conv(x)
        
        x = self.depthwise_conv(x)
        x = self.project_conv(x)
        
        if self.use_residual:
            x += identity
        
        return x