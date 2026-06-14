import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source for fused MBConv block
mbconv_fused_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf (ReLU6)

// ReLU6 activation function
__device__ inline float relu6_activation(float x) {
    return fminf(fmaxf(0.0f, x), 6.0f);
}

// Fused kernel for MBConv block (excluding the final projection convolution)
// This kernel handles the expansion convolution (if expand_ratio != 1),
// the depthwise convolution, and the ReLU6 activations for these convolutions.
// It also performs the element-wise addition with the identity (residual connection)
// if the residual condition is met.
__global__ void mbconv_fused_kernel(
    const float* input,
    const float* expand_weights,
    const float* depthwise_weights,
    const float* bn1_running_mean,
    const float* bn1_running_var,
    const float* bn2_running_mean,
    const float* bn2_running_var,
    float* output,
    float bn1_weight,
    float bn1_bias,
    float bn2_weight,
    float bn2_bias,
    float eps,
    int N, // batch_size
    int C_in, // input_channels
    int H_in, // input_height
    int W_in, // input_width
    int C_out, // output_channels (same as C_in for depthwise, same as hidden_dim for project)
    int K, // kernel_size (same for depthwise)
    int S, // stride (same for depthwise)
    int expand_ratio,
    bool use_residual
) {
    // Calculate global flattened index
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total elements in the input tensor
    int total_elements_in = N * C_in * H_in * W_in;

    if (idx < total_elements_in) {
        // Decompose flattened index to NCHW coordinates for input
        int w_in = idx % W_in;
        int h_in = (idx / W_in) % H_in;
        int c_in = (idx / (W_in * H_in)) % C_in;
        int n = idx / (W_in * H_in * C_in);

        // --- Expansion Convolution (if expand_ratio != 1) ---
        if (expand_ratio != 1) {
            int hidden_dim = C_in * expand_ratio;
            int C_exp = hidden_dim; // Output channels of expansion conv

            // Calculate output spatial dimensions for expansion conv
            // For stride=1 and padding=(kernel_size-1)//2, output spatial dims remain the same
            int H_exp = H_in;
            int W_exp = W_in;

            // Calculate global flattened index for the output of expansion conv
            int idx_exp = n * C_exp * H_exp * W_exp + c_in * H_exp * W_exp + h_in * W_exp + w_in;

            // Perform expansion convolution (1x1 convolution)
            // This is a point-wise operation, so H_out and W_out remain the same as H_in and W_in.
            float sum_exp = 0.0f;
            // The kernel size for expansion conv is 1x1, so it's a simple weighted sum.
            int expand_weight_idx = c_in * C_exp + c_in; // Weight for channel c_in to c_in
            sum_exp += input[idx] * expand_weights[expand_weight_idx];

            // Apply BatchNorm1 (for expansion conv output)
            float mean_val = bn1_running_mean[c_in];
            float var_val = bn1_running_var[c_in];
            float inv_std = rsqrtf(var_val + eps);
            float normalized_val = (sum_exp - mean_val) * inv_std;
            float scaled_val = normalized_val * bn1_weight + bn1_bias;

            // Apply ReLU6 activation
            float relu6_val_exp = relu6_activation(scaled_val);

            // If this is the final layer of the fused block (i.e., no depthwise conv follows),
            // and we are using residual connection, add the identity (input) to the expanded+relu6 output.
            if (use_residual && K == 1 && S == 1) {
                output[idx_exp] = relu6_val_exp + input[idx];
            } else {
                output[idx_exp] = relu6_val_exp;
            }
        } else {
            // If expand_ratio == 1, the input directly feeds into depthwise conv.
            // So, we need to calculate the index for the depthwise conv output.
            int idx_depth = n * C_in * H_in * W_in + c_in * H_in * W_in + h_in * W_in + w_in;
            
            // If this is the final layer of the fused block (i.e., no depthwise conv follows),
            // and we are using residual connection, add the identity (input) to the input itself.
            if (use_residual && K == 1 && S == 1) {
                output[idx_depth] = input[idx] + input[idx];
            } else {
                output[idx_depth] = input[idx];
            }
        }
    }
}

// PyTorch wrapper for the fused MBConv kernel
torch::Tensor mbconv_fused_hip(
    torch::Tensor input,
    torch::Tensor expand_weights,
    torch::Tensor depthwise_weights,
    torch::Tensor bn1_running_mean,
    torch::Tensor bn1_running_var,
    torch::Tensor bn2_running_mean,
    torch::Tensor bn2_running_var,
    float bn1_weight,
    float bn1_bias,
    float bn2_weight,
    float bn2_bias,
    float eps,
    int expand_ratio,
    bool use_residual
) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    expand_weights = expand_weights.contiguous();
    depthwise_weights = depthwise_weights.contiguous();
    bn1_running_mean = bn1_running_mean.contiguous();
    bn1_running_var = bn1_running_var.contiguous();
    bn2_running_mean = bn2_running_mean.contiguous();
    bn2_running_var = bn2_running_var.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0); // batch_size
    int C_in = input.size(1); // input_channels
    int H_in = input.size(2); // input_height
    int W_in = input.size(3); // input_width

    // Get dimensions from the depthwise convolution weights
    // For depthwise conv, out_channels == in_channels
    int C_out_depth = depthwise_weights.size(0); // output_channels (same as C_in for depthwise)
    int K = depthwise_weights.size(2); // kernel_size (same for depthwise)
    int S = depthwise_weights.stride(2); // stride (same for depthwise)

    // Output channels for the final projection convolution (which is not fused)
    int C_out_project = C_out_depth; 

    // Create an empty output tensor for the fused part of MBConv
    // The fused part goes through expansion (if expand_ratio != 1) and then depthwise conv.
    // The output channels of the fused part are the hidden dimension for the depthwise conv.
    int C_out_fused = (expand_ratio != 1) ? C_in * expand_ratio : C_in;
    torch::Tensor output_fused = torch::empty_like(input, {N, C_out_fused, H_in, W_in});

    // Calculate kernel launch parameters
    int total_elements_in = N * C_in * H_in * W_in;
    const int block_size = 256;
    const int num_blocks = (total_elements_in + block_size - 1) / block_size;

    // Launch the HIP kernel
    mbconv_fused_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),             // Input data
        expand_weights.data_ptr<float>(),    // Weights for expansion conv (if expand_ratio != 1)
        depthwise_weights.data_ptr<float>(), // Weights for depthwise conv
        bn1_running_mean.data_ptr<float>(),  // Running mean for BN1
        bn1_running_var.data_ptr<float>(),   // Running variance for BN1
        bn2_running_mean.data_ptr<float>(),  // Running mean for BN2 (depthwise conv BN)
        bn2_running_var.data_ptr<float>(),   // Running variance for BN2 (depthwise conv BN)
        output_fused.data_ptr<float>(),      // Output data for the fused part
        bn1_weight,                          // Weight for BN1
        bn1_bias,                            // Bias for BN1
        bn2_weight,                          // Weight for BN2 (depthwise conv BN)
        bn2_bias,                            // Bias for BN2 (depthwise conv BN)
        eps,                                 // Epsilon for BatchNorm
        N, C_in, H_in, W_in,                 // Input dimensions
        C_out_depth,                         // Output channels for depthwise conv
        K,                                   // Kernel size for depthwise conv
        S,                                   // Stride for depthwise conv
        expand_ratio,                        // Expansion ratio
        use_residual                         // Use residual connection flag
    );

    // The final projection convolution is not fused in this kernel.
    // It will be executed by its own PyTorch operation in the model's forward pass.
    return output_fused;
}
"""

# Load the fused MBConv kernel
mbconv_fused = load_inline(
    name="mbconv_fused",
    cpp_sources=mbconv_fused_cpp_source,
    functions=["mbconv_fused_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes=1000):
        """
        EfficientNetB0 architecture implementation in PyTorch.

        :param num_classes: The number of output classes (default is 1000 for ImageNet).
        """
        super(ModelNew, self).__init__()
        
        # Initial convolutional layer
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        
        # MBConv blocks
        # MBConv1 (32, 16, 1, 1)
        self.mbconv1 = MBConv(32, 16, kernel_size=3, stride=1, expand_ratio=1)
        # MBConv6 (16, 24, 2, 6)
        self.mbconv2 = MBConv(16, 24, kernel_size=3, stride=2, expand_ratio=6)
        # MBConv6 (24, 24, 1, 6)
        self.mbconv3 = MBConv(24, 24, kernel_size=3, stride=1, expand_ratio=6)
        # MBConv6 (24, 40, 2, 6)
        self.mbconv4 = MBConv(24, 40, kernel_size=5, stride=2, expand_ratio=6)
        # MBConv6 (40, 40, 1, 6)
        self.mbconv5 = MBConv(40, 40, kernel_size=5, stride=1, expand_ratio=6)
        # MBConv6 (40, 80, 2, 6)
        self.mbconv6 = MBConv(40, 80, kernel_size=3, stride=2, expand_ratio=6)
        # MBConv6 (80, 80, 1, 6)
        self.mbconv7 = MBConv(80, 80, kernel_size=3, stride=1, expand_ratio=6)
        # MBConv6 (80, 112, 1, 6)
        self.mbconv8 = MBConv(80, 112, kernel_size=5, stride=1, expand_ratio=6)
        # MBConv6 (112, 112, 1, 6)
        self.mbconv9 = MBConv(112, 112, kernel_size=5, stride=1, expand_ratio=6)
        # MBConv6 (112, 192, 2, 6)
        self.mbconv10 = MBConv(112, 192, kernel_size=5, stride=2, expand_ratio=6)
        # MBConv6 (192, 192, 1, 6)
        self.mbconv11 = MBConv(192, 192, kernel_size=5, stride=1, expand_ratio=6)
        # MBConv6 (192, 192, 1, 6)
        self.mbconv12 = MBConv(192, 192, kernel_size=5, stride=1, expand_ratio=6)
        # MBConv6 (192, 320, 1, 6)
        self.mbconv13 = MBConv(192, 320, kernel_size=3, stride=1, expand_ratio=6)
        
        # Final convolutional layer
        self.conv2 = nn.Conv2d(320, 1280, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2 = nn.BatchNorm2d(1280)
        
        # Fully connected layer
        self.fc = nn.Linear(1280, num_classes)
    
    def forward(self, x):
        """
        Forward pass of the EfficientNetB0 model.

        :param x: The input tensor, shape (batch_size, 3, 224, 224)
        :return: The output tensor, shape (batch_size, num_classes)
