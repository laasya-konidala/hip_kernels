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
#include <torch/extension.h>

__global__ void relu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = (input[idx] > 0.0f) ? input[idx] : 0.0f;
    }
}

torch::Tensor relu_hip(torch::Tensor input) {
    auto size = input.numel();
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), output.data_ptr<float>(), size);

    return output;
}
"""

relu_op = load_inline(
    name="relu",
    cpp_sources=relu_cpp_source,
    functions=["relu_hip"],
    verbose=True,
)

# Custom HIP kernel for BatchNorm2d forward pass
# This kernel performs the normalization using the running mean and variance
# and then scales and shifts by gamma and beta.
batchnorm2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

__global__ void batchnorm2d_kernel(
    const float* input, float* output,
    const float* running_mean, const float* running_var,
    const float* gamma, const float* beta,
    float epsilon, int N, int C, int H, int W) {

    int total_elements = N * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H * W)) % C;
        int c_idx = (idx / (H * W)) % C;

        float val = input[idx];

        // BatchNorm formula: y = gamma * ((x - mean) / sqrt(var + epsilon)) + beta
        float norm_val = (val - running_mean[c_idx]) / sqrtf(running_var[c_idx] + epsilon);
        output[idx] = gamma[c_idx] * norm_val + beta[c_idx];
    }
}

torch::Tensor batchnorm2d_hip(
    torch::Tensor input, torch::Tensor running_mean, torch::Tensor running_var,
    torch::Tensor gamma, torch::Tensor beta, float epsilon) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    running_mean = running_mean.contiguous();
    running_var = running_var.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    // Get dimensions from the input tensor
    auto N = input.size(0);
    auto C = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);

    auto output = torch::empty_like(input);

    const int total_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    batchnorm2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        epsilon, N, C, H, W);

    return output;
}
"""

batchnorm2d_op = load_inline(
    name="batchnorm2d",
    cpp_sources=batchnorm2d_cpp_source,
    functions=["batchnorm2d_hip"],
    verbose=True,
)

# Custom HIP kernel for AdaptiveAvgPool2d((1, 1))
# This kernel reduces the spatial dimensions (H, W) of each feature map to 1x1
# by taking the average of all elements in that feature map.
adaptive_avgpool2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void adaptive_avgpool2d_kernel(
    const float* input, float* output,
    int N, int C, int H_in, int W_in, int H_out, int W_out) {

    // For AdaptiveAvgPool2d((1, 1)), H_out and W_out are always 1.
    // Each thread computes the average for one (N, C) slice.
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C) {
        int n = idx / C;
        int c = idx % C;

        float sum = 0.0f;
        int total_elements_in_slice = H_in * W_in;

        // Calculate the starting index for the current (n, c) slice in the input tensor (NCHW format)
        long long input_slice_offset = n * C * H_in * W_in + c * H_in * W_in;

        // Sum all elements in the current (n, c) slice
        for (int i = 0; i < total_elements_in_slice; ++i) {
            sum += input[input_slice_offset + i];
        }

        // Store the average in the output tensor (NCHW format)
        // The output spatial dimensions are 1x1, so the index is simply n * C + c
        output[n * C + c] = sum / total_elements_in_slice;
    }
}

torch::Tensor adaptive_avgpool2d_hip(torch::Tensor input) {
    // Ensure the input tensor is on the correct device and is contiguous
    input = input.contiguous();

    // Get dimensions from the input tensor
    auto N = input.size(0);
    auto C = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);

    // For AdaptiveAvgPool2d((1, 1)), the output spatial dimensions are fixed at 1x1
    auto H_out = 1;
    auto W_out = 1;

    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    const int total_nc_pairs = N * C;
    const int block_size = 256;
    const int num_blocks = (total_nc_pairs + block_size - 1) / block_size;

    adaptive_avgpool2d_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out);

    return output;
}
"""

adaptive_avgpool2d_op = load_inline(
    name="adaptive_avgpool2d",
    cpp_sources=adaptive_avgpool2d_cpp_source,
    functions=["adaptive_avgpool2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        EfficientNetB2 architecture implementation with custom HIP kernels.

        :param num_classes: The number of output classes (default is 1000 for ImageNet).
        """
        super(ModelNew, self).__init__()
        
        # Define the EfficientNetB2 architecture components
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = relu_op.relu_hip
        
        # Define the MBConv blocks
        self.mbconv1 = self._make_mbconv_block(32, 96, 1, 3)
        self.mbconv2 = self._make_mbconv_block(96, 144, 2, 6)
        self.mbconv3 = self._make_mbconv_block(144, 192, 2, 6)
        self.mbconv4 = self._make_mbconv_block(192, 288, 2, 6)
        self.mbconv5 = self._make_mbconv_block(288, 384, 1, 6)
        
        # Final layers
        self.conv_final = nn.Conv2d(384, 1408, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn_final = nn.BatchNorm2d(1408)
        self.avgpool = adaptive_avgpool2d_op.adaptive_avgpool2d_hip
        self.fc = nn.Linear(1408, num_classes)
    
    def _make_mbconv_block(self, in_channels, out_channels, stride, expand_ratio):
        """
        Helper function to create a MBConv block.

        :param in_channels: Number of input channels.
        :param out_channels: Number of output channels.
        :param stride: Stride for the depthwise convolution.
        :param expand_ratio: Expansion ratio for the MBConv block.
        :return: A sequential container of layers forming the MBConv block.
        """
        layers = []
        expanded_channels = in_channels * expand_ratio
        
        # Expansion phase
        if expand_ratio != 1:
            layers.append(nn.Conv2d(in_channels, expanded_channels, kernel_size=1, stride=1, padding=0, bias=False))
            layers.append(nn.BatchNorm2d(expanded_channels))
            layers.append(relu_op.relu_hip)
        
        # Depthwise convolution
        layers.append(nn.Conv2d(expanded_channels, expanded_channels, kernel_size=3, stride=stride, padding=1, groups=expanded_channels, bias=False))
        layers.append(nn.BatchNorm2d(expanded_channels))
        layers.append(relu_op.relu_hip)
        
        # Squeeze and Excitation
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        layers.append(nn.Conv2d(expanded_channels, expanded_channels // 4, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(relu_op.relu_hip)
        layers.append(nn.Conv2d(expanded_channels // 4, expanded_channels, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.Sigmoid())
        
        # Output phase
        layers.append(nn.Conv2d(expanded_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass of the EfficientNetB2 model.

        :param x: The input tensor, shape (batch_size, 3, 224, 224)
        :return: The output tensor, shape (batch_size, num_classes)
        """
        x = self.relu(batchnorm2d_op.batchnorm2d_hip(self.conv1(x), self.bn1.running_mean, self.bn1.running_var, self.bn1.weight, self.bn1.bias, self.bn1.eps))
        x = self.mbconv1(x)
        x = self.mbconv2(x)
        x = self.mbconv3(x)
        x = self.mbconv4(x)
        x = self.mbconv5(x)
        x = self.relu(batchnorm2d_op.batchnorm2d_hip(self.conv_final(x), self.bn_final.running_mean, self.bn_final.running_var, self.bn_final.weight, self.bn_final.bias, self.bn_final.eps))
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x