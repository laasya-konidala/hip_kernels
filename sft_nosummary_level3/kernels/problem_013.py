import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

transition_layer_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void fused_bn_relu_conv_avgpool_kernel(
    const float* input, const float* gamma, const float* beta, const float* conv_weight,
    float* output, int N, int C_in, int H_in, int W_in, int C_out, int H_out, int W_out,
    int kernel_size, int stride) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        float sum = 0.0f;
        int total_elements = H_out * W_out;

        for (int h_out = 0; h_out < H_out; ++h_out) {
            for (int w_out = 0; w_out < W_out; ++w_out) {
                int h_in_start = h_out * stride;
                int w_in_start = w_out * stride;

                float current_sum = 0.0f;
                int conv_elements = 0;

                for (int c_in = 0; c_in < C_in; ++c_in) {
                    for (int kh = 0; kh < kernel_size; ++kh) {
                        for (int kw = 0; kw < kernel_size; ++kw) {
                            int h_in = h_in_start + kh;
                            int w_in = w_in_start + kw;

                            if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in * H_in * W_in +
                                                h_in * W_in + w_in;
                                int weight_idx = c_idx * C_in * kernel_size * kernel_size +
                                                 c_in * kernel_size * kernel_size +
                                                 kh * kernel_size + kw;
                                current_sum += input[input_idx] * conv_weight[weight_idx];
                                conv_elements++;
                            }
                        }
                    }
                }

                if (conv_elements > 0) {
                    current_sum /= conv_elements;
                }

                int bn_idx = n_idx * C_out * H_out * W_out +
                             c_idx * H_out * W_out +
                             h_out * W_out + w_out;
                float bn_val = gamma[c_idx] * current_sum + beta[c_idx];

                // ReLU activation
                float relu_val = fmaxf(0.0f, bn_val);

                output[n_idx * C_out * H_out * W_out +
                       c_idx * H_out * W_out +
                       h_out * W_out + w_out] = relu_val;
            }
        }
    }
}

torch::Tensor fused_bn_relu_conv_avgpool_hip(
    torch::Tensor input, torch::Tensor gamma, torch::Tensor beta, torch::Tensor conv_weight,
    int kernel_size, int stride) {

    // Ensure input is on CUDA device
    input = input.cuda();
    gamma = gamma.cuda();
    beta = beta.cuda();
    conv_weight = conv_weight.cuda();

    // Get dimensions from input tensor
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Get dimensions from convolution weight tensor
    int C_out = conv_weight.size(0);
    int kernel_size_conv = conv_weight.size(2); // Assuming square kernel

    // Output dimensions calculation for AvgPool2d
    int H_out = (H_in - kernel_size) / stride + 1;
    int W_out = (W_in - kernel_size) / stride + 1;

    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    const int block_size_x = 16; // Block size for N dimension
    const int block_size_y = 16; // Block size for C_out dimension

    dim3 grid_dim(H_out, W_out, N);
    dim3 block_dim(block_size_x, block_size_y);

    fused_bn_relu_conv_avgpool_kernel<<<grid_dim, block_dim>>>(
        input.data_ptr<float>(), gamma.data_ptr<float>(), beta.data_ptr<float>(),
        conv_weight.data_ptr<float>(), output.data_ptr<float>(),
        N, C_in, H_in, W_in, C_out, H_out, W_out, kernel_size, stride
    );

    return output;
}
"""

fused_ops = load_inline(
    name="fused_transition_layer",
    cpp_sources=transition_layer_cpp_source,
    functions=["fused_bn_relu_conv_avgpool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_input_features: int, num_output_features: int):
        super(ModelNew, self).__init__()
        
        # Store the custom fused operation loaded from the HIP kernel
        self.fused_bn_relu_conv_avgpool = fused_ops.fused_bn_relu_conv_avgpool_hip
        
        # Initialize BatchNorm2d parameters (gamma and beta)
        self.bn_gamma = nn.Parameter(torch.ones(num_input_features))
        self.bn_beta = nn.Parameter(torch.zeros(num_input_features))
        
        # Initialize Conv2d weights
        self.conv_weight = nn.Parameter(torch.randn(num_output_features, num_input_features, 1, 1))

    def forward(self, x):
        # Call the fused HIP kernel for BN, ReLU, Conv, and AvgPool
        return self.fused_bn_relu_conv_avgpool(
            x, self.bn_gamma, self.bn_beta, self.conv_weight, kernel_size=2, stride=2
        )