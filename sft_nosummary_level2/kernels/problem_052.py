import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_activation_bn_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf

__global__ void conv_activation_bn_kernel(
    const float* conv_out_ptr, float* bn_out_ptr,
    const float* gamma_ptr, const float* beta_ptr,
    const float* running_mean_ptr, const float* running_var_ptr,
    int N, int C, int H, int W, float eps) {

    int total_elements = N * C * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        // Calculate spatial index from flattened index
        int w = idx % W;
        int h = (idx / W) % H;
        int c = (idx / (W * H)) % C;
        int n = idx / (C * H * W);

        float x = conv_out_ptr[idx];

        // Activation function: tanh(softplus(x)) * x
        // softplus(x) = log(1 + exp(x))
        // tanh(y) = (exp(y) - exp(-y)) / (exp(y) + exp(-y))
        float softplus_x = logf(1.0f + expf(x));
        float tanh_softplus_x = tanhf(softplus_x);
        float activated_x = tanh_softplus_x * x;

        // BatchNorm calculation
        // y = gamma * ((x - running_mean) / sqrt(running_var + eps)) + beta
        float normalized_x = (activated_x - running_mean_ptr[c]) / sqrtf(running_var_ptr[c] + eps);
        float scaled_normalized_x = gamma_ptr[c] * normalized_x;
        bn_out_ptr[idx] = scaled_normalized_x + beta_ptr[c];
    }
}

torch::Tensor conv_activation_bn_hip(
    torch::Tensor conv_out, torch::Tensor gamma, torch::Tensor beta,
    torch::Tensor running_mean, torch::Tensor running_var, float eps) {

    auto N = conv_out.size(0);
    auto C = conv_out.size(1);
    auto H = conv_out.size(2);
    auto W = conv_out.size(3);

    auto bn_out = torch::empty_like(conv_out);

    const int block_size = 256;
    const int total_elements = N * C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    conv_activation_bn_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(), bn_out.data_ptr<float>(),
        gamma.data_ptr<float>(), beta.data_ptr<float>(),
        running_mean.data_ptr<float>(), running_var.data_ptr<float>(),
        N, C, H, W, eps);

    return bn_out;
}
"""

conv_activation_bn = load_inline(
    name="conv_activation_bn",
    cpp_sources=conv_activation_bn_cpp_source,
    functions=["conv_activation_bn_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Optimized model that performs a convolution, a fused activation (tanh(softplus(x)) * x),
    and then Batch Normalization using a custom HIP kernel."""
    def __init__(self, in_channels, out_channels, kernel_size, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.bn = nn.BatchNorm2d(out_channels, eps=eps, momentum=momentum).cuda()

        # Store parameters for the custom kernel
        self.gamma = self.bn.weight
        self.beta = self.bn.bias
        self.running_mean = self.bn.running_mean
        self.running_var = self.bn.running_var
        self.eps = self.bn.eps

        # Load the custom HIP kernel
        self.conv_activation_bn_op = conv_activation_bn

    def forward(self, x):
        x = self.conv(x)
        
        # Call the fused activation and batch normalization HIP kernel
        return self.conv_activation_bn_op.conv_activation_bn_hip(
            x, self.gamma, self.beta, self.running_mean, self.running_var, self.eps
        )