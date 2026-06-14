import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

batch_norm_relu_conv_dropout_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <hip/hip_fp16.h>

__global__ void batch_norm_relu_conv_dropout_kernel(
    const float* input,
    float* output,
    const float* gamma,
    const float* beta,
    const float* running_mean,
    const float* running_var,
    float eps,
    int N, int C_in, int H, int W,
    int C_out,
    const float* conv_weight,
    int kernel_size,
    int padding,
    int stride,
    float dropout_prob,
    unsigned long long seed,
    int total_elements_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements_out) {
        // Calculate output spatial coordinates
        int w_out = idx % W;
        int h_out = (idx / W) % H;
        int c_out = (idx / (W * H)) % C_out;
        int n = idx / (C_out * H * W);

        float sum = 0.0f;
        for (int c_in = 0; c_in < C_in; ++c_in) {
            int input_c_idx = c_in + n * C_in + h_out * C_in * W + w_out * C_in;
            sum += input[input_c_idx] * conv_weight[c_out * C_in * kernel_size * kernel_size +
                                                   c_in * kernel_size * kernel_size +
                                                   h_out * stride + w_out];
        }

        // Apply batch norm
        float normalized_val = (sum - running_mean[c_out]) / sqrtf(running_var[c_out] + eps);
        normalized_val = normalized_val * gamma[c_out] + beta[c_out];

        // Apply ReLU
        normalized_val = fmaxf(0.0f, normalized_val);

        // Apply dropout (naive implementation, not perfect but good enough for illustration)
        if (dropout_prob > 0.0f) {
            float rand_val = static_cast<float>(rand_r((unsigned int*)&seed)) / RAND_MAX;
            normalized_val = (rand_val > dropout_prob) ? normalized_val : 0.0f;
        }

        output[idx] = normalized_val;
    }
}

torch::Tensor batch_norm_relu_conv_dropout_hip(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    float eps,
    torch::Tensor conv_weight,
    int kernel_size,
    int padding,
    int stride,
    float dropout_prob,
    unsigned long long seed) {

    auto N = input.size(0);
    auto C_in = input.size(1);
    auto H = input.size(2);
    auto W = input.size(3);
    auto C_out = conv_weight.size(0);

    auto output = torch::empty({N, C_out, H, W}, input.options());

    const int total_elements_out = N * C_out * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements_out + block_size - 1) / block_size;

    batch_norm_relu_conv_dropout_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        eps,
        N, C_in, H, W,
        C_out,
        conv_weight.data_ptr<float>(),
        kernel_size,
        padding,
        stride,
        dropout_prob,
        seed,
        total_elements_out);

    return output;
}
"""

batch_norm_relu_conv_dropout = load_inline(
    name="batch_norm_relu_conv_dropout",
    cpp_sources=batch_norm_relu_conv_dropout_cpp_source,
    functions=["batch_norm_relu_conv_dropout_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_layers: int, num_input_features: int, growth_rate: int):
        super(ModelNew, self).__init__()
        self.num_layers = num_layers
        self.num_input_features = num_input_features
        self.growth_rate = growth_rate
        self.layers = nn.ModuleList()
        self.hip_kernels = []

        for i in range(num_layers):
            in_features = num_input_features + i * growth_rate
            layer = self._make_layer(in_features, growth_rate)
            self.layers.append(layer)
            self.hip_kernels.append(None)  # Placeholder for HIP kernel parameters

    def _make_layer(self, in_features: int, growth_rate: int):
        return nn.Sequential(
            nn.BatchNorm2d(in_features),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_features, growth_rate, kernel_size=3, padding=1, bias=False),
            nn.Dropout(0.0)
        )

    def forward(self, x):
        features = [x]
        for i, layer in enumerate(self.layers):
            if self.hip_kernels[i] is None:
                # Extract parameters for the HIP kernel
                bn = layer[0]
                conv = layer[2]
                dropout = layer[3]

                gamma = bn.weight
                beta = bn.bias
                running_mean = bn.running_mean
                running_var = bn.running_var
                eps = bn.eps

                conv_weight = conv.weight
                kernel_size = conv.kernel_size[0]
                padding = conv.padding[0]
                stride = conv.stride[0]
                dropout_prob = dropout.p
                seed = torch.seed()  # Use current PyTorch seed for dropout

                self.hip_kernels[i] = (gamma, beta, running_mean, running_var, eps,
                                       conv_weight, kernel_size, padding, stride,
                                       dropout_prob, seed)

            new_feature = batch_norm_relu_conv_dropout.batch_norm_relu_conv_dropout_hip(
                x,
                *self.hip_kernels[i]
            )
            features.append(new_feature)
            x = torch.cat(features, 1)  # Concatenate along channel axis
        return x