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

__global__ void relu_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = (in[idx] > 0.0f) ? in[idx] : 0.0f;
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

# Custom HIP kernel for max pooling (2x2, stride 2)
max_pool2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void max_pool2d_kernel(const float* in, float* out, int N, int C, int H_in, int W_in, int H_out, int W_out) {
    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C) {
        int base_idx_in = n_idx * C * H_in * W_in + c_idx * H_in * W_in;
        int base_idx_out = n_idx * C * H_out * W_out + c_idx * H_out * W_out;

        for (int h_out = threadIdx.x; h_out < H_out; h_out += blockDim.x) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                int current_idx_out = base_idx_out + h_out * W_out + w_out;
                float max_val = -INFINITY;

                int h_start = h_out * 2;
                int w_start = w_out * 2;

                for (int h = 0; h < 2; ++h) {
                    for (int w = 0; w < 2; ++w) {
                        int current_idx_in = base_idx_in + (h_start + h) * W_in + (w_start + w);
                        max_val = fmaxf(max_val, in[current_idx_in]);
                    }
                }
                out[current_idx_out] = max_val;
            }
        }
    }
}

torch::Tensor max_pool2d_hip(torch::Tensor input) {
    // Input tensor is expected to be NCHW format
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");

    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Fixed kernel size and stride for max_pool2d_hip
    int kernel_size = 2;
    int stride = 2;

    int H_out = (H_in + stride - 1) / stride;
    int W_out = (W_in + stride - 1) / stride;

    auto out = torch::empty({N, C, H_out, W_out}, input.options());

    const int block_size_x = 32; // Block size for H dimension
    const int num_blocks_x = H_out;
    const int num_blocks_y = C;

    dim3 grid(num_blocks_x, num_blocks_y);
    dim3 block(block_size_x);

    max_pool2d_kernel<<<grid, block>>>(
        input.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H_in, W_in, H_out, W_out
    );

    return out;
}
"""

max_pool2d_op = load_inline(
    name="max_pool2d",
    cpp_sources=max_pool2d_cpp_source,
    functions=["max_pool2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes) -> None:
        super(ModelNew, self).__init__()
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1).cuda()
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1).cuda()
        
        # Fully connected layers
        self.fc1 = nn.Linear(in_features=16*5*5, out_features=120).cuda()
        self.fc2 = nn.Linear(in_features=120, out_features=84).cuda()
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes).cuda()

        # Custom HIP operations
        self.relu_op = relu_op
        self.max_pool2d_op = max_pool2d_op

    def forward(self, x):
        # Ensure input is on CUDA device
        if not x.is_cuda:
            x = x.cuda()

        # First convolutional layer
        x = self.conv1(x)
        
        # ReLU activation
        x = self.relu_op.relu_hip(x)
        
        # Max pooling
        x = self.max_pool2d_op.max_pool2d_hip(x)
        
        # Second convolutional layer
        x = self.conv2(x)
        
        # ReLU activation
        x = self.relu_op.relu_hip(x)
        
        # Max pooling
        x = self.max_pool2d_op.max_pool2d_hip(x)
        
        # Flatten the output for the fully connected layers
        x = x.view(-1, 16*5*5)
        
        # First fully connected layer
        x = self.fc1(x)
        
        # ReLU activation
        x = self.relu_op.relu_hip(x)
        
        # Second fully connected layer
        x = self.fc2(x)
        
        # ReLU activation
        x = self.relu_op.relu_hip(x)
        
        # Final fully connected layer
        x = self.fc3(x)
        
        return x