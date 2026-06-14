import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_relu_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void conv_relu_kernel(const float* input, const float* weight, float* output,
                                 int N, int C_in, int H_in, int W_in,
                                 int C_out, int K, int S, int P) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int H_out = (H_in + 2 * P - K) / S + 1;
        int W_out = (W_in + 2 * P - K) / S + 1;

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                float sum = 0.0f;
                int output_idx = n_idx * C_out * H_out * W_out +
                                  c_out_idx * H_out * W_out +
                                  h_out * W_out + w_out;

                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in = h_out * S + k_h - P;
                            int w_in = w_out * S + k_w - P;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in_idx * H_in * W_in +
                                                h_in * W_in + w_in;
                                int weight_idx = c_out_idx * C_in * K * K +
                                                 c_in_idx * K * K +
                                                 k_h * K + k_w;
                                sum += input[input_idx] * weight[weight_idx];
                            }
                        }
                    }
                }
                output[output_idx] = fmaxf(0.0f, sum);
            }
        }
    }
}

torch::Tensor conv_relu_hip(torch::Tensor input, torch::Tensor weight, int stride, int padding) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel

    // Calculate output dimensions
    int H_out = (H_in + 2 * padding - K) / stride + 1;
    int W_out = (W_in + 2 * padding - K) / stride + 1;

    // Create output tensor on the same device as input
    auto output = torch::zeros({N, C_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size_x = 16; // Threads per block in X dimension
    const int block_size_y = 16; // Threads per block in Y dimension
    dim3 threads(block_size_x, block_size_y);
    dim3 blocks((N + block_size_x - 1) / block_size_x, (C_out + block_size_y - 1) / block_size_y);

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv_relu_kernel,
                       blocks,
                       threads,
                       0, // shared memory size (0 for this kernel as no shared memory is used)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, H_in, W_in,
                       C_out, K, stride, padding);

    return output;
}
"""

conv_relu = load_inline(
    name="conv_relu",
    cpp_sources=conv_relu_cpp_source,
    functions=["conv_relu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        super(ModelNew, self).__init__()
        
        # Store the custom HIP operations
        self.conv_relu_op = conv_relu
        
        # VGG16 architecture: 5 blocks of convolutional layers followed by max pooling
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Block 5
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True), # This ReLU will be fused with the previous Conv2d
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        # Fully connected layers
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.0),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.0),
            nn.Linear(4096, num_classes)
        )
    
    def forward(self, x):
        # Iterate through the features module and apply custom HIP kernels where applicable
        for module in self.features:
            if isinstance(module, nn.Conv2d):
                # Get the next module which should be a ReLU
                next_module = next(self.features.children())
                if isinstance(next_module, nn.ReLU):
                    # Fuse Conv2d and ReLU using the custom HIP kernel
                    x = self.conv_relu_op.conv_relu_hip(x, module.weight, module.stride[0], module.padding[0])
                    # Skip the next ReLU module as it's now fused
                    next(self.features.children())
                else:
                    # If the next module is not ReLU, perform the convolution normally
                    x = module(x)
            elif isinstance(module, nn.ReLU):
                # If a standalone ReLU is encountered (e.g., after MaxPool2d), apply it normally
                x = module(x)
            elif isinstance(module, nn.MaxPool2d):
                # MaxPool2d is not fused and is applied normally
                x = module(x)
        
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x