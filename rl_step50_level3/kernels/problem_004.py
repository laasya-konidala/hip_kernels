import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for element-wise ReLU activation
relu_kernel_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void relu_kernel(const float* input, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        output[idx] = (input[idx] > 0.0f) ? input[idx] : 0.0f;
    }
}

// PyTorch wrapper function for ReLU kernel
torch::Tensor relu_hip(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Create an output tensor with the same shape and type as input
    auto output = torch::empty_like(input);

    // Get the total number of elements
    auto size = input.numel();

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    relu_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        size
    );

    return output;
}
"""

# Load the ReLU HIP kernel
relu_hip_module = load_inline(
    name="relu_hip_module",
    cpp_sources=relu_kernel_source,
    functions=["relu_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise addition
elementwise_add_kernel_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// PyTorch wrapper function for element-wise addition kernel
torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    // Ensure inputs are on CUDA and are contiguous
    TORCH_CHECK(a.is_cuda(), "Tensor 'a' must be on CUDA device.");
    TORCH_CHECK(b.is_cuda(), "Tensor 'b' must be on CUDA device.");
    a = a.contiguous();
    b = b.contiguous();

    // Create an output tensor with the same shape and type as 'a'
    auto out = torch::empty_like(a);

    // Get the total number of elements
    auto size = a.numel();

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    elementwise_add_kernel<<<num_blocks, block_size>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        out.data_ptr<float>(),
        size
    );

    return out;
}
"""

# Load the element-wise addition HIP kernel
elementwise_add_hip_module = load_inline(
    name="elementwise_add_hip_module",
    cpp_sources=elementwise_add_kernel_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

# Define the HIP kernel for 2D max pooling (2x2 window, stride 2)
max_pool2d_2x2_stride2_kernel_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void max_pool2d_2x2_stride2_kernel(const float* input, float* output,
                                             int N, int C, int H_in, int W_in,
                                             int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = N * C * H_out * W_out;

    if (idx < total_output_elements) {
        // Decompose idx into N, C, H_out, W_out coordinates
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int c = (idx / (W_out * H_out)) % C;
        int n = idx / (W_out * H_out * C);

        float max_val = -FLT_MAX; // Initialize with a very small float value

        // Calculate the starting indices in the input tensor for the current 2x2 window
        int h_start = h_out * 2;
        int w_start = w_out * 2;

        // Iterate over the 2x2 window in the input tensor
        for (int h = 0; h < 2; ++h) {
            for (int w = 0; w < 2; ++w) {
                // Calculate the linear index for the input element
                int input_idx = n * (C * H_in * W_in) + c * (H_in * W_in) + (h_start + h) * W_in + (w_start + w);
                if (input[input_idx] > max_val) {
                    max_val = input[input_idx];
                }
            }
        }
        // Store the maximum value in the output tensor
        output[idx] = max_val;
    }
}

// PyTorch wrapper function for 2D max pooling (2x2 window, stride 2) kernel
torch::Tensor max_pool2d_2x2_stride2_hip(torch::Tensor input) {
    // Ensure input is on CUDA and is contiguous
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get input dimensions
    TORCH_CHECK(input.dim() == 4, "Input tensor must be 4-dimensional (N, C, H, W)");
    int N = input.size(0);
    int C = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Calculate output dimensions for 2x2 max pooling with stride 2
    int H_out = H_in / 2;
    int W_out = W_in / 2;

    // Create an output tensor with the same options (dtype, device) as input
    auto output = torch::empty({N, C, H_out, W_out}, input.options());

    // Get the total number of output elements
    auto total_output_elements = N * C * H_out * W_out;

    // Define block and grid dimensions for kernel launch
    const int block_size = 256;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    max_pool2d_2x2_stride2_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H_in, W_in,
        H_out, W_out
    );

    return output;
}
"""

# Load the 2D max pooling (2x2 window, stride 2) HIP kernel
max_pool2d_2x2_stride2_hip_module = load_inline(
    name="max_pool2d_2x2_stride2_hip_module",
    cpp_sources=max_pool2d_2x2_stride2_kernel_source,
    functions=["max_pool2d_2x2_stride2_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes):
        """
        LeNet-5 architecture implementation in PyTorch with custom HIP kernels.

        :param num_classes: The number of output classes.
        """
        super(ModelNew, self).__init__()
        
        # Store references to the custom HIP kernel modules
        self.relu_op = relu_hip_module
        self.elementwise_add_op = elementwise_add_hip_module
        self.max_pool2d_2x2_stride2_op = max_pool2d_2x2_stride2_hip_module
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=6, kernel_size=5, stride=1).cuda()
        self.conv2 = nn.Conv2d(in_channels=6, out_channels=16, kernel_size=5, stride=1).cuda()
        
        # Fully connected layers
        self.fc1 = nn.Linear(in_features=16*5*5, out_features=120).cuda()
        self.fc2 = nn.Linear(in_features=120, out_features=84).cuda()
        self.fc3 = nn.Linear(in_features=84, out_features=num_classes).cuda()
    
    def forward(self, x):
        """
        Forward pass of the LeNet-5 model.

        :param x: The input tensor, shape (batch_size, 1, 32, 32)
        :return: The output tensor, shape (batch_size, num_classes)
        """
        # First convolutional layer with ReLU activation and max pooling
        x = self.conv1(x)
        x = self.relu_op.relu_hip(x)
        x = self.max_pool2d_2x2_stride2_op.max_pool2d_2x2_stride2_hip(x)
        
        # Second convolutional layer with ReLU activation and max pooling
        x = self.conv2(x)
        x = self.relu_op.relu_hip(x)
        x = self.max_pool2d_2x2_stride2_op.max_pool2d_2x2_stride2_hip(x)
        
        # Flatten the output for the fully connected layers
        x = x.view(-1, 16*5*5)
        
        # First fully connected layer with ReLU activation
        x = self.fc1(x)
        x = self.relu_op.relu_hip(x)
        
        # Second fully connected layer with ReLU activation
        x = self.fc2(x)
        x = self.relu_op.relu_hip(x)
        
        # Final fully connected layer
        x = self.fc3(x)
        
        return x

# Test code for the LeNet-5 model (larger batch & image)
batch_size = 4096
num_classes = 20

def get_inputs():
    return [torch.rand(batch_size, 1, 32, 32).cuda()]

def get_init_inputs():
    return [num_classes]