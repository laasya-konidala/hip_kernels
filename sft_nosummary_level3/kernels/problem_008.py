import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

resnet_basic_block_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void fused_conv_bn_relu_kernel(
    const float* input, const float* weight, const float* running_mean, const float* running_var,
    float* output, float epsilon, int N, int C_in, int H_in, int W_in, int C_out, int kernel_size,
    int stride, int padding) {

    int total_output_elements = N * C_out * (H_in + 2 * padding - kernel_size) / stride + 1 * (W_in + 2 * padding - kernel_size) / stride + 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_output_elements) {
        // Calculate output spatial coordinates
        int w_out = idx % ((W_in + 2 * padding - kernel_size) / stride + 1);
        int h_out = (idx / ((W_in + 2 * padding - kernel_size) / stride + 1)) % ((H_in + 2 * padding - kernel_size) / stride + 1);
        int c_out = (idx / ((W_in + 2 * padding - kernel_size) / stride + 1) / ((H_in + 2 * padding - kernel_size) / stride + 1)) % C_out;
        int n = idx / (total_output_elements / N);

        float sum = 0.0f;
        // Perform convolution (NCHW format)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int kh = 0; kh < kernel_size; ++kh) {
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int h_in = h_out * stride + kh - padding;
                    int w_in = w_out * stride + kw - padding;
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        sum += input[n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in] *
                               weight[c_out * C_in * kernel_size * kernel_size + c_in * kernel_size * kernel_size + kh * kernel_size + kw];
                    }
                }
            }
        }

        // BatchNorm2d calculation
        float mean_val = running_mean[c_out];
        float var_val = running_var[c_out];
        float inv_std = 1.0f / sqrtf(var_val + epsilon);

        float normalized = (sum - mean_val) * inv_std;

        // ReLU activation
        output[n * C_out * (H_in + 2 * padding - kernel_size) / stride + 1 * (W_in + 2 * padding - kernel_size) / stride + 1 +
               c_out * (H_in + 2 * padding - kernel_size) / stride + 1 * (W_in + 2 * padding - kernel_size) / stride + 1] = fmaxf(0.0f, normalized);
    }
}

__global__ void fused_conv_bn_kernel(
    const float* input, const float* weight, const float* running_mean, const float* running_var,
    float* output, float epsilon, int N, int C_in, int H_in, int W_in, int C_out, int kernel_size,
    int stride, int padding) {

    int total_output_elements = N * C_out * (H_in + 2 * padding - kernel_size) / stride + 1 * (W_in + 2 * padding - kernel_size) / stride + 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_output_elements) {
        // Calculate output spatial coordinates
        int w_out = idx % ((W_in + 2 * padding - kernel_size) / stride + 1);
        int h_out = (idx / ((W_in + 2 * padding - kernel_size) / stride + 1)) % ((H_in + 2 * padding - kernel_size) / stride + 1);
        int c_out = (idx / ((W_in + 2 * padding - kernel_size) / stride + 1) / ((H_in + 2 * padding - kernel_size) / stride + 1)) % C_out;
        int n = idx / (total_output_elements / N);

        float sum = 0.0f;
        // Perform convolution (NCHW format)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int kh = 0; kh < kernel_size; ++kh) {
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int h_in = h_out * stride + kh - padding;
                    int w_in = w_out * stride + kw - padding;
                    if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        sum += input[n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in] *
                               weight[c_out * C_in * kernel_size * kernel_size + c_in * kernel_size * kernel_size + kh * kernel_size + kw];
                    }
                }
            }
        }

        // BatchNorm2d calculation
        float mean_val = running_mean[c_out];
        float var_val = running_var[c_out];
        float inv_std = 1.0f / sqrtf(var_val + epsilon);

        output[n * C_out * (H_in + 2 * padding - kernel_size) / stride + 1 * (W_in + 2 * padding - kernel_size) / stride + 1 +
               c_out * (H_in + 2 * padding - kernel_size) / stride + 1 * (W_in + 2 * padding - kernel_size) / stride + 1] = (sum - mean_val) * inv_std;
    }
}

__global__ void fused_elementwise_add_relu_kernel(
    const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float sum = a[idx] + b[idx];
        out[idx] = fmaxf(0.0f, sum);
    }
}

torch::Tensor fused_conv_bn_relu_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor running_mean, torch::Tensor running_var,
    float epsilon, int stride, int padding) {

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);
    auto kernel_size = weight.size(2);

    auto output = torch::empty({N, C_out, (H_in + 2 * padding - kernel_size) / stride + 1, (W_in + 2 * padding - kernel_size) / stride + 1}, input.options());

    const int block_size = 256;
    const int total_elements = N * C_out * (H_in + 2 * padding - kernel_size) / stride + 1 * (W_in + 2 * padding - kernel_size) / stride + 1;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_conv_bn_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        output.data_ptr<float>(), epsilon, N, C_in, H_in, W_in, C_out, kernel_size, stride, padding);

    return output;
}

torch::Tensor fused_conv_bn_hip(
    torch::Tensor input, torch::Tensor weight, torch::Tensor running_mean, torch::Tensor running_var,
    float epsilon, int stride, int padding) {

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);
    auto kernel_size = weight.size(2);

    auto output = torch::empty({N, C_out, (H_in + 2 * padding - kernel_size) / stride + 1, (W_in + 2 * padding - kernel_size) / stride + 1}, input.options());

    const int block_size = 256;
    const int total_elements = N * C_out * (H_in + 2 * padding - kernel_size) / stride + 1 * (W_in + 2 * padding - kernel_size) / stride + 1;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_conv_bn_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        output.data_ptr<float>(), epsilon, N, C_in, H_in, W_in, C_out, kernel_size, stride, padding);

    return output;
}

torch::Tensor fused_elementwise_add_relu_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::empty_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    fused_elementwise_add_relu_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

fused_ops = load_inline(
    name="fused_ops",
    cpp_sources=resnet_basic_block_cpp_source,
    functions=["fused_conv_bn_relu_hip", "fused_conv_bn_hip", "fused_elementwise_add_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ModelNew, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels * self.expansion),
        )
        self.stride = stride
        self.fused_conv_bn_relu_op = fused_ops.fused_conv_bn_relu_hip
        self.fused_conv_bn_op = fused_ops.fused_conv_bn_hip
        self.fused_elementwise_add_relu_op = fused_ops.fused_elementwise_add_relu_hip

    def forward(self, x):
        identity = x

        # Fused Conv1 + BN1 + ReLU
        out = self.fused_conv_bn_relu_op(x, self.conv1.weight, self.bn1.running_mean, self.bn1.running_var, self.bn1.eps, self.conv1.stride[0], self.conv1.padding[0])

        # Fused Conv2 + BN2
        out = self.fused_conv_bn_op(out, self.conv2.weight, self.bn2.running_mean, self.bn2.running_var, self.bn2.eps, self.conv2.stride[0], self.conv2.padding[0])

        if self.stride != 1 or in_channels != out_channels:
            identity = self.downsample(x)

        # Fused Elementwise Add + ReLU
        out = self.fused_elementwise_add_relu_op(out, identity)

        return out