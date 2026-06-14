import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for element-wise addition
elementwise_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Custom HIP kernel for element-wise concatenation along the channel dimension
# This kernel assumes NCHW format for all input and output tensors.
concatenate_channels_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void concatenate_channels_kernel(const float* x_ptr, const float* new_feature_ptr, float* out_ptr,
                                            int B, int C_x, int H, int W, int C_new_feature) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = B * (C_x + C_new_feature) * H * W;

    if (idx < total_elements_out) {
        // Decompose idx into B, C, H, W coordinates for the OUTPUT
        // These calculations assume row-major (C-style) indexing for a flattened tensor
        int w_out = idx % W;
        int h_out = (idx / (W)) % H;
        int c_out = (idx / (W * H)) % (C_x + C_new_feature);
        int b_out = idx / ((C_x + C_new_feature) * H * W);

        // Determine which input tensor (x or new_feature) the current output channel 'c_out' belongs to
        if (c_out < C_x) {
            // Belongs to the 'x' tensor
            int c_in = c_out;
            // Calculate index in the 'x' tensor (NCHW format)
            int input_idx = b_out * (C_x * H * W) + c_in * (H * W) + h_out * W + w_out;
            out_ptr[idx] = x_ptr[input_idx];
        } else {
            // Belongs to the 'new_feature' tensor
            int c_in = c_out - C_x;
            // Calculate index in the 'new_feature' tensor (NCHW format)
            int input_idx = b_out * (C_new_feature * H * W) + c_in * (H * W) + h_out * W + w_out;
            out_ptr[idx] = new_feature_ptr[input_idx];
        }
    }
}

torch::Tensor concatenate_channels_hip(torch::Tensor x, torch::Tensor new_feature) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    new_feature = new_feature.contiguous();

    // Get dimensions from the input tensors
    // All tensors are assumed to have the same batch size, height, and width
    int B = x.size(0);
    int C_x = x.size(1);
    int H = x.size(2);
    int W = x.size(3);

    int C_new_feature = new_feature.size(1);

    // Create the output tensor with the combined channel dimension
    auto out = torch::zeros({B, C_x + C_new_feature, H, W}, x.options());

    const int block_size = 256;
    const int total_elements_out = B * (C_x + C_new_feature) * H * W;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    concatenate_channels_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        new_feature.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C_x, H, W, C_new_feature
    );

    return out;
}
"""

# Load the custom HIP kernels
elementwise_add = load_inline(
    name="elementwise_add",
    cpp_sources=elementwise_add_cpp_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

concatenate_channels = load_inline(
    name="concatenate_channels",
    cpp_sources=concatenate_channels_cpp_source,
    functions=["concatenate_channels_hip"],
    verbose=True,
)

class DenseBlock(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        """
        :param num_layers: The number of layers in the dense block
        :param num_input_features: The number of input feature maps
        :param growth_rate: The growth rate for the dense block (new features added per layer)
        """
        super(DenseBlock, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(self._make_layer(num_input_features + i * growth_rate, growth_rate))
        self.layers = nn.ModuleList(layers)
        self.concat_op = concatenate_channels

    def _make_layer(self, in_features: int, growth_rate: int):
        """
        Creates a single layer with BatchNorm, ReLU, Conv2D, and Dropout.
        """
        return nn.Sequential(
            nn.BatchNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False),
            nn.Dropout(0.0)
        )

    def forward(self, x):
        """
        :param x: Input tensor of shape (batch_size, num_input_features, height, width)
        :return: Concatenated output tensor with shape (batch_size, num_output_features, height, width)
        """
        features = [x]
        for layer in self.layers:
            new_feature = layer(x)
            # Use the custom HIP kernel for concatenation along the channel dimension
            x = self.concat_op.concatenate_channels_hip(x, new_feature)
            features.append(new_feature)
        return x

class TransitionLayer(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        """
        :param num_input_features: The number of input feature maps
        :param num_output_features: The number of output feature maps
        """
        super(TransitionLayer, self).__init__()
        self.transition = nn.Sequential(
            nn.BatchNorm2d(num_input_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_input_features, num_output_features, kernel_size=1, bias=False),
            nn.AvgPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        """
        :param x: Input tensor of shape (batch_size, num_input_features, height, width)
        :return: Downsampled tensor with reduced number of feature maps
        """
        return self.transition(x)

class ModelNew(nn.Module):
    def __init__(self, growth_rate: int = 32, num_classes: int = 1000):
        """
        :param growth_rate: The growth rate of the DenseNet (new features added per layer)
        :param num_classes: The number of output classes for classification
        """
        super(ModelNew, self).__init__()

        # Initial convolution and pooling
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # Each dense block is followed by a transition layer, except the last one
        num_features = 64
        block_layers = [6, 12, 24, 16]  # Corresponding layers in DenseNet121

        self.dense_blocks = nn.ModuleList()
        self.transition_layers = nn.ModuleList()

        for i, num_layers in enumerate(block_layers):
            block = DenseBlock(num_layers=num_layers, num_input_features=num_features, growth_rate=growth_rate)
            self.dense_blocks.append(block)
            num_features = num_features + num_layers * growth_rate

            if i != len(block_layers) - 1:
                transition = TransitionLayer(num_input_features=num_features, num_output_features=num_features // 2)
                self.transition_layers.append(transition)
                num_features = num_features // 2

        # Final batch norm and classifier
        self.final_bn = nn.BatchNorm2d(num_features)
        self.classifier = nn.Linear(num_features, num_classes)
        self.elementwise_add_op = elementwise_add

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        :param x: Input tensor of shape (batch_size, 3, height, width)
        :return: Output tensor of shape (batch_size, num_classes)
        """
        x = self.features(x)

        for i, block in enumerate(self.dense_blocks):
            x = block(x)
            if i != len(self.dense_blocks) - 1:
                x = self.transition_layers[i](x)

        x = self.final_bn(x)
        x = F.relu(x, inplace=True)
        x = F.adaptive_avg_pool2d(x, (1, 1)).view(x.size(0), -1)
        x = self.classifier(x)
        return x

# Testing the DenseNet121 model
batch_size = 10
num_classes = 10
height, width = 224, 224  # Standard input size for DenseNet

def get_inputs():
    return [torch.rand(batch_size, 3, height, width)]

def get_init_inputs():
    return [32, num_classes]