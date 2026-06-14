import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused MBConv block
fused_mbconv_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf (ReLU6)

// ReLU6 activation function
__device__ inline float relu6_activation(float x) {
    return fminf(fmaxf(0.0f, x), 6.0f);
}

// Fused kernel for MBConv block (depthwise separable convolution)
// This kernel takes an input tensor, applies a depthwise convolution,
// then a pointwise convolution, and finally a ReLU6 activation.
// It fuses the operations of the depthwise convolution, pointwise convolution,
// and ReLU6 activation into a single kernel for potential performance gains.
__global__ void fused_mbconv_kernel(
    const float* input,
    const float* depthwise_weights,
    const float* pointwise_weights,
    const float* bn1_running_mean,
    const float* bn1_running_var,
    const float* bn2_running_mean,
    const float* bn2_running_var,
    float* output,
    float bn1_weight,
    float bn1_bias,
    float bn2_weight,
    float bn2_bias,
    float bn1_eps,
    float bn2_eps,
    int N, // batch_size
    int C_in, // input_channels
    int H_in, // input_height
    int W_in, // input_width
    int C_out, // output_channels
    int kernel_size, // depthwise_kernel_size (assumed square)
    int stride,
    int padding,
    int expand_ratio) {

    // Calculate global flattened index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total elements in the output tensor
    int total_output_elements = N * C_out * H_in * W_in;

    if (idx < total_output_elements) {
        // Decompose flattened index to N, C, H, W coordinates for the OUTPUT
        // These calculations assume row-major (NCHW) tensor format
        int w_out = idx % W_in;
        int h_out = (idx / W_in) % H_in;
        int c_out = (idx / (W_in * H_in)) % C_out;
        int n = idx / (W_in * H_in * C_out);

        // --- First Convolution (1x1 Pointwise) ---
        // This convolution increases the channel dimension from C_in to C_in * expand_ratio
        int C_mid = C_in * expand_ratio;

        // Output of the first 1x1 convolution (before activation and batch norm)
        float conv1_out_val = 0.0f;

        // Iterate over input channels for the first convolution
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Calculate index for input tensor (N, C_in, H_in, W_in)
            int input_idx = n * (C_in * H_in * W_in) + c_in * (H_in * W_in) + h_out * W_in + w_out;

            // Calculate index for pointwise_weights tensor (C_mid, C_in, 1, 1)
            // Since kernel_size=1, spatial dimensions (H, W) are 0
            int pointwise_weights_idx = c_out * (C_in * 1 * 1) + c_in * (1 * 1) + 0 * 1 + 0;

            conv1_out_val += input[input_idx] * pointwise_weights[pointwise_weights_idx];
        }

        // Apply Batch Normalization 1 (for the output of the first 1x1 convolution)
        // The running_mean and running_var are per-channel statistics.
        // The weight and bias are learnable parameters for BN.
        float bn1_mean = bn1_running_mean[c_out];
        float bn1_var = bn1_running_var[c_out];

        // BN formula: y = weight * (x - mean) / sqrt(var + eps) + bias
        float bn1_inv_std = rsqrtf(bn1_var + bn1_eps);
        conv1_out_val = bn1_weight * (conv1_out_val - bn1_mean) * bn1_inv_std + bn1_bias;

        // Apply ReLU6 activation
        conv1_out_val = relu6_activation(conv1_out_val);

        // --- Second Convolution (Depthwise) ---
        // This convolution maintains the channel dimension (C_mid)
        // Output of the second convolution (before activation and batch norm)
        float conv2_out_val = 0.0f;

        // Iterate over depthwise channels (which is C_mid)
        for (int c_mid = 0; c_mid < C_mid; ++c_mid) {
            // Calculate index for the first convolution's output (N, C_mid, H_in, W_in)
            int conv1_out_idx = n * (C_mid * H_in * W_in) + c_mid * (H_in * W_in) + h_out * W_in + w_out;

            // Calculate index for depthwise_weights tensor (C_mid, 1, kernel_size, kernel_size)
            // For depthwise convolution, the channel index for the weight tensor is the same as the input/output channel.
            int depthwise_weights_idx = c_mid * (1 * kernel_size * kernel_size) + 0 * (kernel_size * kernel_size) +
                                       (kernel_size / 2) * kernel_size + (kernel_size / 2); // Center of kernel

            conv2_out_val += conv1_out_val * depthwise_weights[depthwise_weights_idx];
        }

        // Apply Batch Normalization 2 (for the output of the depthwise convolution)
        float bn2_mean = bn2_running_mean[c_out];
        float bn2_var = bn2_running_var[c_out];

        float bn2_inv_std = rsqrtf(bn2_var + bn2_eps);
        conv2_out_val = bn2_weight * (conv2_out_val - bn2_mean) * bn2_inv_std + bn2_bias;

        // Apply ReLU6 activation
        conv2_out_val = relu6_activation(conv2_out_val);

        // --- Third Convolution (1x1 Pointwise) ---
        // This convolution decreases the channel dimension from C_mid to C_out
        // Output of the third 1x1 convolution (final output of the MBConv block)
        float conv3_out_val = 0.0f;

        // Iterate over input channels for the third convolution (which is C_mid)
        for (int c_mid = 0; c_mid < C_mid; ++c_mid) {
            // Calculate index for the second convolution's output (N, C_mid, H_in, W_in)
            int conv2_out_idx = n * (C_mid * H_in * W_in) + c_mid * (H_in * W_in) + h_out * W_in + w_out;

            // Calculate index for pointwise_weights tensor (C_out, C_mid, 1, 1)
            int pointwise_weights_idx = c_out * (C_mid * 1 * 1) + c_mid * (1 * 1) + 0 * 1 + 0;

            conv3_out_val += conv2_out_val * pointwise_weights[pointwise_weights_idx];
        }

        // Store the final output value
        // The index for the output tensor (N, C_out, H_in, W_in)
        int output_idx = n * (C_out * H_in * W_in) + c_out * (H_in * W_in) + h_out * W_in + w_out;
        output[output_idx] = conv3_out_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_mbconv_hip(
    torch::Tensor input,
    torch::Tensor depthwise_weights,
    torch::Tensor pointwise_weights,
    torch::Tensor bn1_running_mean,
    torch::Tensor bn1_running_var,
    torch::Tensor bn2_running_mean,
    torch::Tensor bn2_running_var,
    float bn1_weight,
    float bn1_bias,
    float bn2_weight,
    float bn2_bias,
    float bn1_eps,
    float bn2_eps,
    int kernel_size,
    int stride,
    int padding,
    int expand_ratio) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    depthwise_weights = depthwise_weights.contiguous();
    pointwise_weights = pointwise_weights.contiguous();
    bn1_running_mean = bn1_running_mean.contiguous();
    bn1_running_var = bn1_running_var.contiguous();
    bn2_running_mean = bn2_running_mean.contiguous();
    bn2_running_var = bn2_running_var.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0); // batch_size
    int C_in = input.size(1); // input_channels
    int H_in = input.size(2); // input_height
    int W_in = input.size(3); // input_width

    int C_out = pointwise_weights.size(0); // output_channels (from the final 1x1 convolution)
    int C_mid = C_in * expand_ratio; // intermediate channels (from the first 1x1 convolution)

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty_like(input, {N, C_out, H_in, W_in});

    // Calculate kernel launch parameters
    int total_output_elements = N * C_out * H_in * W_in;
    const int block_size = 256; // A common block size, adjust for optimal performance
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_mbconv_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        depthwise_weights.data_ptr<float>(),
        pointwise_weights.data_ptr<float>(),
        bn1_running_mean.data_ptr<float>(),
        bn1_running_var.data_ptr<float>(),
        bn2_running_mean.data_ptr<float>(),
        bn2_running_var.data_ptr<float>(),
        output.data_ptr<float>(),
        bn1_weight,
        bn1_bias,
        bn2_weight,
        bn2_bias,
        bn1_eps,
        bn2_eps,
        N, C_in, H_in, W_in, C_out,
        kernel_size, stride, padding, expand_ratio);

    return output;
}
"""

# Load the fused MBConv kernel
fused_mbconv = load_inline(
    name="fused_mbconv",
    cpp_sources=fused_mbconv_cpp_source,
    functions=["fused_mbconv_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        EfficientNetB1 architecture implementation.

        :param num_classes: The number of output classes (default is 1000 for ImageNet).
        """
        super(ModelNew, self).__init__()
        
        # Initial convolutional layer
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # MBConv blocks
        # The first MBConv block (mbconv1) will be partially fused
        # The subsequent MBConv blocks will remain as separate operations
        self.mbconv1_fused = self._make_fused_mbconv_block(32, 16, 1, 1)
        self.mbconv2 = self._make_mbconv_block(16, 24, 2, 6)
        self.mbconv3 = self._make_mbconv_block(24, 40, 2, 6)
        self.mbconv4 = self._make_mbconv_block(40, 80, 2, 6)
        self.mbconv5 = self._make_mbconv_block(80, 112, 1, 6)
        self.mbconv6 = self._make_mbconv_block(112, 192, 2, 6)
        self.mbconv7 = self._make_mbconv_block(192, 320, 1, 6)
        
        # Final convolutional layer
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        
        # Fully connected layer
        self.fc = nn.Linear(1280, num_classes)
    
    def _make_fused_mbconv_block(self, in_channels, out_channels, stride, expand_ratio):
        """
        Creates a fused MBConv block using the custom HIP kernel.

        :param in_channels: Number of input channels.
        :param out_channels: Number of output channels.
        :param stride: Stride of the depthwise convolution.
        :param expand_ratio: Expansion ratio for the hidden layer.
        :return: A sequential MBConv block.
        """
        hidden_dim = round(in_channels * expand_ratio)
        
        # The first 1x1 convolution (pointwise) and its batch norm
        conv1 = nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False)
        bn1 = nn.BatchNorm2d(hidden_dim)
        
        # The depthwise convolution and its batch norm
        conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False)
        bn2 = nn.BatchNorm2d(hidden_dim)
        
        # The second 1x1 convolution (pointwise) and its batch norm
        conv3 = nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        bn3 = nn.BatchNorm2d(out_channels)
