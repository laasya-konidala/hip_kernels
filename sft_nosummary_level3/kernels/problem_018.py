import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

fire_module_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void relu_kernel(float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = (out[idx] > 0.0f) ? out[idx] : 0.0f;
    }
}

__global__ void cat_kernel(const float* expand1x1_out_ptr, const float* expand3x3_out_ptr, float* out_ptr,
                           int B, int H, int W, int C1, int C2) {
    int b_idx = blockIdx.z;
    int h_idx = blockIdx.y;
    int w_idx = blockIdx.x;

    if (b_idx < B && h_idx < H && w_idx < W) {
        int base_idx = b_idx * H * W + h_idx * W + w_idx;

        for (int c_idx = 0; c_idx < C1; ++c_idx) {
            int in_idx = base_idx * (C1 + C2) + c_idx;
            int out_idx = base_idx * (C1 + C2) + c_idx;
            out_ptr[out_idx] = expand1x1_out_ptr[in_idx];
        }

        for (int c_idx = 0; c_idx < C2; ++c_idx) {
            int in_idx = base_idx * (C1 + C2) + C1 + c_idx;
            int out_idx = base_idx * (C1 + C2) + C1 + c_idx;
            out_ptr[out_idx] = expand3x3_out_ptr[in_idx];
        }
    }
}

torch::Tensor relu_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), size);
    hipMemcpy(out.data_ptr<float>(), x.data_ptr<float>(), size * sizeof(float), hipMemcpyDeviceToDevice);

    return out;
}

torch::Tensor cat_hip(torch::Tensor expand1x1_out, torch::Tensor expand3x3_out) {
    auto B = expand1x1_out.size(0);
    auto H = expand1x1_out.size(2);
    auto W = expand1x1_out.size(3);
    auto C1 = expand1x1_out.size(1);
    auto C2 = expand3x3_out.size(1);

    auto out = torch::empty({B, C1 + C2, H, W}, expand1x1_out.options());

    const int block_x = 16;
    const int block_y = 16;
    const int block_z = 1;
    dim3 blocks(W / block_x, H / block_y, B / block_z);
    dim3 threads(block_x, block_y, block_z);

    cat_kernel<<<blocks, threads>>>(
        expand1x1_out.data_ptr<float>(),
        expand3x3_out.data_ptr<float>(),
        out.data_ptr<float>(),
        B, H, W, C1, C2
    );

    return out;
}
"""

fire_module_ops = load_inline(
    name="fire_module",
    cpp_sources=fire_module_cpp_source,
    functions=["relu_hip", "cat_hip"],
    verbose=True,
)

class FireModuleNew(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        super(FireModuleNew, self).__init__()
        
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1)
        self.squeeze_activation = fire_module_ops.relu_hip
        
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1)
        self.expand1x1_activation = fire_module_ops.relu_hip
        
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1)
        self.expand3x3_activation = fire_module_ops.relu_hip
    
    def forward(self, x):
        x = self.squeeze_activation(self.squeeze(x))
        return fire_module_ops.cat_hip(
            self.expand1x1_activation(self.expand1x1(x)),
            self.expand3x3_activation(self.expand3x3(x))
        )

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        
        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=7, stride=2),
            nn.ReLU(inplace=True),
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
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return torch.flatten(x, 1)