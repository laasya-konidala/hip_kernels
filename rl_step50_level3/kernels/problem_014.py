import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

densenet_concat_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void densenet_concat_kernel(const float* x_ptr, const float* new_feature_ptr, float* out_ptr,
                                       int batch_size, int num_input_features, int growth_rate,
                                       int height, int width, int total_new_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = batch_size * total_new_features * height * width;

    if (idx < total_elements_out) {
        int w_out = idx % width;
        int h_out = (idx / (width)) % height;
        int c_out = (idx / (width * height)) % total_new_features;
        int b_out = idx / (total_new_features * height * width);

        int spatial_stride = height * width;

        if (c_out < num_input_features) {
            // Belongs to the original 'x' tensor
            int c_in = c_out;
            int input_idx = b_out * num_input_features * spatial_stride + c_in * spatial_stride + h_out * width + w_out;
            out_ptr[idx] = x_ptr[input_idx];
        } else {
            // Belongs to the 'new_feature' tensor
            int c_in = c_out - num_input_features;
            int input_idx = b_out * growth_rate * spatial_stride + c_in * spatial_stride + h_out * width + w_out;
            out_ptr[idx] = new_feature_ptr[input_idx];
        }
    }
}

torch::Tensor densenet_concat_hip(torch::Tensor x, torch::Tensor new_feature) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    new_feature = new_feature.contiguous();

    // Get dimensions from the input tensors
    int batch_size = x.size(0);
    int num_input_features = x.size(1);
    int growth_rate = new_feature.size(1);
    int height = x.size(2);
    int width = x.size(3);

    int total_new_features = num_input_features + growth_rate;

    // Create the output tensor with the correct shape and options (dtype, device) as 'x'
    auto out = torch::zeros({batch_size, total_new_features, height, width}, x.options());

    // Calculate kernel launch parameters
    int total_elements_out = batch_size * total_new_features * height * width;
    const int block_size = 256;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    // Launch the HIP kernel
    densenet_concat_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),           // Pointer to the original 'x' features
        new_feature.data_ptr<float>(), // Pointer to the new features
        out.data_ptr<float>(),          // Pointer to the output tensor
        batch_size,                    // Batch size
        num_input_features,            // Number of input features for 'x'
        growth_rate,                   // Growth rate (number of features in 'new_feature')
        height,                        // Height
        width,                         // Width
        total_new_features             // Total number of features in the output
    );

    return out;
}
"""

densenet_concat = load_inline(
    name="densenet_concat",
    cpp_sources=densenet_concat_cpp_source,
    functions=["densenet_concat_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        """
        :param num_layers: The number of layers in the dense block
        :param num_input_features: The number of input feature maps
        :param growth_rate: The growth rate for the dense block (new features added per layer)
        """
        super(ModelNew, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(self._make_layer(num_input_features + i * growth_rate, growth_rate))
        self.layers = nn.ModuleList(layers)
        self.densenet_concat = densenet_concat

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
            # x = torch.cat(features, 1)  # Concatenate along channel axis
            x = self.densenet_concat.densenet_concat_hip(x, new_feature)
        return x
    
batch_size = 10
num_layers = 6
num_input_features = 32
growth_rate = 32
height, width = 224, 224

def get_inputs():
    return [torch.rand(batch_size, num_input_features, height, width)]

def get_init_inputs():
    return [num_layers, num_input_features , growth_rate]