import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for concatenating two tensors along the channel dimension
concatenate_channels_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void concatenate_channels_kernel(
    const float* a_ptr, int C_a, int H, int W,
    const float* b_ptr, int C_b,
    float* out_ptr, int C_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = C_out * H * W;

    if (idx < total_elements_out) {
        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int c_out = idx / (W * H);

        int spatial_stride = H * W;

        if (c_out < C_a) {
            int c_in_a = c_out;
            int input_idx_a = c_in_a * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = a_ptr[input_idx_a];
        } else {
            int c_in_b = c_out - C_a;
            int input_idx_b = c_in_b * spatial_stride + h_out * W + w_out;
            out_ptr[idx] = b_ptr[input_idx_b];
        }
    }
}

torch::Tensor concatenate_channels_hip(torch::Tensor a, torch::Tensor b) {
    TORCH_CHECK(a.is_cuda(), "Input tensor 'a' must be on GPU");
    TORCH_CHECK(b.is_cuda(), "Input tensor 'b' must be on GPU");
    TORCH_CHECK(a.is_floating_point(), "Input tensor 'a' must be a floating-point type");
    TORCH_CHECK(b.is_floating_point(), "Input tensor 'b' must be a floating-point type");
    TORCH_CHECK(a.dtype() == torch::kFloat32, "Input tensor 'a' must be float32");
    TORCH_CHECK(b.dtype() == torch::kFloat32, "Input tensor 'b' must be float32");

    TORCH_CHECK(a.dim() == 4, "Input tensor 'a' must be 4-dimensional (N, C, H, W)");
    TORCH_CHECK(b.dim() == 4, "Input tensor 'b' must be 4-dimensional (N, C, H, W)");

    TORCH_CHECK(a.size(0) == b.size(0), "Batch sizes must match for concatenation");
    TORCH_CHECK(a.size(2) == b.size(2), "Heights must match for concatenation");
    TORCH_CHECK(a.size(3) == b.size(3), "Widths must match for concatenation");

    int N = a.size(0);
    int C_a = a.size(1);
    int H = a.size(2);
    int W = a.size(3);

    int C_b = b.size(1);

    int C_out = C_a + C_b;

    auto out = torch::empty({N, C_out, H, W}, a.options());

    const int block_size = 256;
    const int num_blocks = (C_out * H * W + block_size - 1) / block_size;

    concatenate_channels_kernel<<<num_blocks, block_size>>>(
        a.data_ptr<float>(), C_a, H, W,
        b.data_ptr<float>(), C_b,
        out.data_ptr<float>(), C_out
    );

    return out;
}
"""

concatenate_channels = load_inline(
    name="concatenate_channels",
    cpp_sources=concatenate_channels_cpp_source,
    functions=["concatenate_channels_hip"],
    verbose=True,
)

class DenseBlockNew(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        """
        :param num_layers: The number of layers in the dense block
        :param num_input_features: The number of input feature maps
        :param growth_rate: The growth rate for the dense block (new features added per layer)
        """
        super(DenseBlockNew, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(self._make_layer(num_input_features + i * growth_rate, growth_rate))
        self.layers = nn.ModuleList(layers)
        self.concatenate_channels_op = concatenate_channels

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
            features.append(new_feature)
            x = self.concatenate_channels_op.concatenate_channels_hip(x, new_feature)
        return x

class TransitionLayerNew(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        """
        :param num_input_features: The number of input feature maps
        :param num_output_features: The number of output feature maps
        """
        super(TransitionLayerNew, self).__init__()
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
            block = DenseBlockNew(num_layers=num_layers, num_input_features=num_features, growth_rate=growth_rate)
            self.dense_blocks.append(block)
            num_features = num_features + num_layers * growth_rate

            if i != len(block_layers) - 1:
                transition = TransitionLayerNew(num_input_features=num_features, num_output_features=num_features // 2)
                self.transition_layers.append(transition)
                num_features = num_features // 2

        # Final batch norm and classifier
        self.final_bn = nn.BatchNorm2d(num_features)
        self.classifier = nn.Linear(num_features, num_classes)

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