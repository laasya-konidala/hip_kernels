import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_bn_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void conv_bn_relu_kernel(const float* input, const float* weight, const float* bias, const float* running_mean, const float* running_var, float* output,
                                   int N, int C_in, int H_in, int W_in, int C_out, int H_out, int W_out, int kernel_size, int stride, int padding) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        float sum = 0.0f;
        int input_c_idx = c_idx / (kernel_size * kernel_size);
        int k_h_start = 0;
        int k_w_start = 0;

        if (stride == 1) {
            k_h_start = -padding;
            k_w_start = -padding;
        }

        for (int kh = k_h_start; kh < k_h_start + kernel_size; ++kh) {
            for (int kw = k_w_start; kw < k_w_start + kernel_size; ++kw) {
                int h_in = n_idx * H_out + (blockIdx.z * stride) + kh;
                int w_in = c_idx % (kernel_size * kernel_size) / kernel_size * (W_out * stride) + (c_idx % kernel_size) * stride + kw;

                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    int input_idx = n_idx * C_in * H_in * W_in + input_c_idx * H_in * W_in + h_in * W_in + w_in;
                    int weight_idx = c_idx * C_in * kernel_size * kernel_size + input_c_idx * kernel_size * kernel_size + (kh - k_h_start) * kernel_size + (kw - k_w_start);
                    sum += input[input_idx] * weight[weight_idx];
                }
            }
        }

        float bias_val = (bias != nullptr) ? bias[c_idx] : 0.0f;
        float running_mean_val = running_mean[input_c_idx];
        float running_var_val = running_var[input_c_idx];

        float normalized_val = (sum + bias_val - running_mean_val) / sqrtf(running_var_val + 1e-5f);
        output[n_idx * C_out * H_out * W_out + c_idx * H_out * W_out + blockIdx.z * H_out + threadIdx.x] = fmaxf(0.0f, normalized_val);
    }
}

torch::Tensor conv_bn_relu_hip(torch::Tensor input, torch::Tensor weight, torch::Tensor bias, torch::Tensor running_mean, torch::Tensor running_var,
                               int stride, int padding) {
    auto N = input.size(0);
    auto C_in = weight.size(1);
    auto H_in = input.size(2);
    auto W_in = input.size(3);
    auto C_out = weight.size(0);
    auto kernel_size = weight.size(2);
    auto H_out = (H_in + 2 * padding - kernel_size) / stride + 1;
    auto W_out = (W_in + 2 * padding - kernel_size) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 32; // Threads per block for X dimension
    const int block_size_y = 1; // Threads per block for Y dimension
    dim3 threads(block_size_x, block_size_y);
    dim3 blocks(W_out, C_out, H_out);

    conv_bn_relu_kernel<<<blocks, threads>>>(
        input.data_ptr<float>(), weight.data_ptr<float>(), bias.defined() ? bias.data_ptr<float>() : nullptr,
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, H_out, W_out, kernel_size, stride, padding
    );

    return output;
}
"""

conv_bn_relu = load_inline(
    name="conv_bn_relu",
    cpp_sources=conv_bn_cpp_source,
    functions=["conv_bn_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000, input_channels=3, alpha=1.0):
        super(ModelNew, self).__init__()
        
        def conv_bn(inp, oup, stride):
            self.conv_bn_layers.append((inp, oup, stride))
            return nn.Sequential()

        def conv_dw(inp, oup, stride):
            self.conv_dw_layers.append((inp, oup, stride))
            return nn.Sequential()

        self.conv_bn_layers = []
        self.conv_dw_layers = []

        self.model = nn.Sequential(
            conv_bn(input_channels, int(32 * alpha), 2),
            conv_dw(int(32 * alpha), int(64 * alpha), 1),
            conv_dw(int(64 * alpha), int(128 * alpha), 2),
            conv_dw(int(128 * alpha), int(128 * alpha), 1),
            conv_dw(int(128 * alpha), int(256 * alpha), 2),
            conv_dw(int(256 * alpha), int(256 * alpha), 1),
            conv_dw(int(256 * alpha), int(512 * alpha), 2),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(512 * alpha), 1),
            conv_dw(int(512 * alpha), int(1024 * alpha), 2),
            conv_dw(int(1024 * alpha), int(1024 * alpha), 1),
            nn.AvgPool2d(7),
        )
        self.fc = nn.Linear(int(1024 * alpha), num_classes)

        # Initialize layers and move to GPU
        for layer in self.model:
            for sub_layer in layer:
                if isinstance(sub_layer, nn.Conv2d):
                    sub_layer.cuda()
                elif isinstance(sub_layer, nn.BatchNorm2d):
                    sub_layer.cuda()
        self.fc.cuda()

        # Store parameters for custom kernel execution
        self.conv_bn_params = []
        self.conv_dw_params = []

        for layer in self.model:
            if len(layer) == 3: # conv_bn
                conv, bn, relu = layer
                self.conv_bn_params.append((conv.weight, conv.bias, bn.running_mean, bn.running_var, conv.stride[0], conv.padding[0]))
            elif len(layer) == 6: # conv_dw
                conv1, bn1, relu1, conv2, bn2, relu2 = layer
                self.conv_dw_params.append((conv1.weight, conv1.bias, bn1.running_mean, bn1.running_var, conv1.stride[0], conv1.padding[0],
                                            conv2.weight, conv2.bias, bn2.running_mean, bn2.running_var, conv2.stride[0], conv2.padding[0]))

    def forward(self, x):
        x = x.cuda()

        for params in self.conv_bn_params:
            weight, bias, running_mean, running_var, stride, padding = params
            x = conv_bn_relu.conv_bn_relu_hip(x, weight, bias, running_mean, running_var, stride, padding)

        for params in self.conv_dw_params:
            depthwise_weight, depthwise_bias, depthwise_running_mean, depthwise_running_var, depthwise_stride, depthwise_padding, \
            pointwise_weight, pointwise_bias, pointwise_running_mean, pointwise_running_var, pointwise_stride, pointwise_padding = params
            
            x = conv_bn_relu.conv_bn_relu_hip(x, depthwise_weight, depthwise_bias, depthwise_running_mean, depthwise_running_var, depthwise_stride, depthwise_padding)
            x = conv_bn_relu.conv_bn_relu_hip(x, pointwise_weight, pointwise_bias, pointwise_running_mean, pointwise_running_var, pointwise_stride, pointwise_padding)

        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x