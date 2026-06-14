import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_bn_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void fused_conv_bn_scale_kernel(
    const float* conv_out_ptr,
    const float* bn_mean_ptr,
    const float* bn_var_ptr,
    const float* bn_gamma_ptr,
    const float* bn_beta_ptr,
    float* output_ptr,
    int N, int C, int H, int W,
    float scaling_factor,
    float epsilon) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H*W)) % C;
        int c_idx = (idx / (H * W)) % C;

        float conv_out_val = conv_out_ptr[idx];
        
        // Batch Normalization calculation
        // y = gamma * (x - mean) / sqrt(var + epsilon) + beta
        // where x is conv_out_val, mean is bn_mean_ptr[c_idx], var is bn_var_ptr[c_idx]
        // gamma is bn_gamma_ptr[c_idx], beta is bn_beta_ptr[c_idx]
        float mean_val = bn_mean_ptr[c_idx];
        float var_val = bn_var_ptr[c_idx];
        float gamma_val = bn_gamma_ptr[c_idx];
        float beta_val = bn_beta_ptr[c_idx];

        float normalized_val = (conv_out_val - mean_val) / sqrtf(var_val + epsilon);
        float scaled_normalized_val = gamma_val * normalized_val;
        float final_bn_val = scaled_normalized_val + beta_val;
        
        // Scaling
        float final_output_val = final_bn_val * scaling_factor;
        
        output_ptr[idx] = final_output_val;
    }
}

torch::Tensor fused_conv_bn_scale_hip(
    torch::Tensor conv_out,
    torch::Tensor bn_mean,
    torch::Tensor bn_var,
    torch::Tensor bn_gamma,
    torch::Tensor bn_beta,
    float scaling_factor,
    float epsilon) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    bn_mean = bn_mean.contiguous();
    bn_var = bn_var.contiguous();
    bn_gamma = bn_gamma.contiguous();
    bn_beta = bn_beta.contiguous();

    // Get dimensions from the input tensors
    // conv_out is the output of the convolution layer, typically NCHW format
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int H = conv_out.size(2);
    int W = conv_out.size(3);

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty_like(conv_out);

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_conv_bn_scale_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),
        bn_mean.data_ptr<float>(),
        bn_var.data_ptr<float>(),
        bn_gamma.data_ptr<float>(),
        bn_beta.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, H, W,
        scaling_factor,
        epsilon
    );

    return output;
}
"""

fused_conv_bn_scale = load_inline(
    name="fused_conv_bn_scale",
    cpp_sources=conv_bn_scale_cpp_source,
    functions=["fused_conv_bn_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Simple model that performs a convolution, applies Batch Normalization, and scales the output.
    Optimized with a custom HIP kernel for fused Batch Normalization and scaling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.bn = nn.BatchNorm2d(out_channels).cuda()
        self.scaling_factor = scaling_factor
        self.epsilon = 1e-5  # A common epsilon value for BatchNorm, can be adjusted if needed
        self.fused_conv_bn_scale = fused_conv_bn_scale

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for Batch Normalization and scaling
        # The parameters for the fused kernel are:
        # 1. conv_out: Output of the convolution layer
        # 2. bn_mean: Running mean from BatchNorm
        # 3. bn_var: Running variance from BatchNorm
        # 4. bn_gamma: Weight parameter from BatchNorm
        # 5. bn_beta: Bias parameter from BatchNorm
        # 6. scaling_factor: Scalar to multiply the BatchNorm output
        # 7. epsilon: Small constant for BatchNorm denominator (sqrt(var + epsilon))
        x = self.fused_conv_bn_scale.fused_conv_bn_scale_hip(
            x,
            self.bn.running_mean,
            self.bn.running_var,
            self.bn.weight,
            self.bn.bias,
            self.scaling_factor,
            self.epsilon
        )
        
        return x