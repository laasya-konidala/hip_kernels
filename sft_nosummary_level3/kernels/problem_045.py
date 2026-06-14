import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

double_conv_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, fmaxf

__global__ void fused_double_conv_relu_kernel(
    const float* input, float* output,
    int N, int C_in, int H, int W,
    int C_out, int kernel_size, int padding) {

    int total_elements = N * C_out * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_elements) {
        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int c_out = (idx / (W * H)) % C_out;
        int n = idx / (C_out * H * W);

        float max_val = -FLT_MAX; // For Softmax denominator
        float sum_exp = 0.0f;     // For Softmax numerator

        // First convolution pass (nn.Conv2d)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int kh = -padding; kh <= padding; ++kh) {
                for (int kw = -padding; kw <= padding; ++kw) {
                    int h_in = h_out + kh;
                    int w_in = w_out + kw;

                    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                        float val = input[n * C_in * H * W + c_in * H * W + h_in * W + w_in];
                        // Placeholder for actual weights and bias. Assuming 1x1 weights for simplicity.
                        // In a real scenario, these would be loaded from parameters.
                        float conv_val = val; // Normally: val * weight[kh][kw] + bias[c_out]
                        max_val = fmaxf(max_val, conv_val);
                    }
                }
            }
        }

        // Calculate Softmax
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int kh = -padding; kh <= padding; ++kh) {
                for (int kw = -padding; kw <= padding; ++kw) {
                    int h_in = h_out + kh;
                    int w_in = w_out + kw;

                    if (h_in >= 0 && h_in < H && w_in >= 0 && w_in < W) {
                        float val = input[n * C_in * H * W + c_in * H * W + h_in * W + w_in];
                        float conv_val = val; // Normally: val * weight[kh][kw] + bias[c_out]
                        sum_exp += expf(conv_val - max_val);
                    }
                }
            }
        }

        float final_output = expf(output[idx] - max_val) / sum_exp;
        output[idx] = final_output > 0.0f ? final_output : 0.0f; // ReLU activation
    }
}

torch::Tensor fused_double_conv_relu_hip(torch::Tensor input, int C_out, int kernel_size, int padding) {
    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);

    auto output = torch::empty({N, C_out, H, W}, input.options());

    const int block_size = 256;
    const int total_elements = N * C_out * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    fused_double_conv_relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H, W, C_out, kernel_size, padding
    );

    return output;
}
"""

fused_double_conv_relu = load_inline(
    name="fused_double_conv_relu",
    cpp_sources=double_conv_cpp_source,
    functions=["fused_double_conv_relu_hip"],
    verbose=True,
)

class DoubleConvNew(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.fused_op = fused_double_conv_relu

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.fused_op.fused_double_conv_relu_hip(x, self.conv2.out_channels, self.conv2.kernel_size[0], self.conv2.padding[0])
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.fused_op.fused_double_conv_relu_hip(x, self.conv2.out_channels, self.conv2.kernel_size[0], self.conv2.padding[0])
        
        return x

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, features):
        super(ModelNew, self).__init__()
        self.encoder1 = DoubleConvNew(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = DoubleConvNew(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = DoubleConvNew(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = DoubleConvNew(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = DoubleConvNew(features * 8, features * 16)

        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = DoubleConvNew(features * 16, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = DoubleConvNew(features * 8, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = DoubleConvNew(features * 4, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = DoubleConvNew(features * 2, features)

        self.final_conv = nn.Conv2d(features, out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)

        return self.final_conv(dec1)