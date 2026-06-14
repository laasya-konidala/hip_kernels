import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For floorf

// Helper function to calculate output dimensions
void calculate_output_dimensions(int N, int C_in, int D_in, int H_in, int W_in,
                                int C_out, int K_d, int K_h, int K_w,
                                int S_d, int S_h, int S_w,
                                int P_d, int P_h, int P_w,
                                int D_d, int D_h, int D_w,
                                int& D_out, int& H_out, int& W_out) {
    D_out = std::floor((D_in + 2 * P_d - D_d * (K_d - 1) - 1) / static_cast<float>(S_d)) + 1;
    H_out = std::floor((H_in + 2 * P_h - D_h * (K_h - 1) - 1) / static_cast<float>(S_h)) + 1;
    W_out = std::floor((W_in + 2 * P_w - D_w * (K_w - 1) - 1) / static_cast<float>(S_w)) + 1;
}

__global__ void conv3d_kernel(const float* input, const float* weight, float* output,
                             int N, int C_in, int D_in, int H_in, int W_in,
                             int C_out, int K_d, int K_h, int K_w,
                             int S_d, int S_h, int S_w,
                             int P_d, int P_h, int P_w,
                             int D_d, int D_h, int D_w) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int D_out, H_out, W_out;
        calculate_output_dimensions(N, C_in, D_in, H_in, W_in,
                                   C_out, K_d, K_h, K_w,
                                   S_d, S_h, S_w,
                                   P_d, P_h, P_w,
                                   D_d, D_h, D_w,
                                   D_out, H_out, W_out);

        int total_output_elements_per_batch = C_out * D_out * H_out * W_out;
        int current_output_offset = n_idx * total_output_elements_per_batch +
                                    c_out_idx * D_out * H_out * W_out;

        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum = 0.0f;
                    int current_output_idx = current_output_offset +
                                             d_out * H_out * W_out +
                                             h_out * W_out + w_out;

                    for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                        for (int k_d = 0; k_d < K_d; ++k_d) {
                            for (int k_h = 0; k_h < K_h; ++k_h) {
                                for (int k_w = 0; k_w < K_w; ++k_w) {
                                    int d_in = d_out * S_d - P_d + k_d * D_d;
                                    int h_in = h_out * S_h - P_h + k_h * D_h;
                                    int w_in = w_out * S_w - P_w + k_w * D_w;

                                    if (d_in >= 0 && d_in < D_in &&
                                        h_in >= 0 && h_in < H_in &&
                                        w_in >= 0 && w_in < W_in) {
                                        int input_idx = n_idx * C_in * D_in * H_in * W_in +
                                                        c_in_idx * D_in * H_in * W_in +
                                                        d_in * H_in * W_in + h_in * W_in + w_in;
                                        int weight_idx = c_out_idx * C_in * K_d * K_h * K_w +
                                                         c_in_idx * K_d * K_h * K_w +
                                                         k_d * K_h * K_w + k_h * K_w + k_w;
                                        sum += input[input_idx] * weight[weight_idx];
                                    }
                                }
                            }
                        }
                    }
                    output[current_output_idx] = sum;
                }
            }
        }
    }
}

torch::Tensor conv3d_hip(torch::Tensor input, torch::Tensor weight,
                         int stride_d, int stride_h, int stride_w,
                         int padding_d, int padding_h, int padding_w,
                         int dilation_d, int dilation_h, int dilation_w) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get input dimensions
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Get weight dimensions
    int C_out = weight.size(0);
    int K_d = weight.size(1);
    int K_h = weight.size(2);
    int K_w = weight.size(3);

    // Calculate output dimensions
    int D_out, H_out, W_out;
    calculate_output_dimensions(N, C_in, D_in, H_in, W_in,
                               C_out, K_d, K_h, K_w,
                               stride_d, stride_h, stride_w,
                               padding_d, padding_h, padding_w,
                               dilation_d, dilation_h, dilation_w,
                               D_out, H_out, W_out);

    // Create output tensor
    auto output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // Define grid and block dimensions for kernel launch
    dim3 grid(N, C_out);
    dim3 block(1, 1); // Each thread processes one (n_idx, c_out_idx) pair

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv3d_kernel,
                       grid,
                       block,
                       0, // shared memory size (not used in this kernel)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, K_d, K_h, K_w,
                       stride_d, stride_h, stride_w,
                       padding_d, padding_h, padding_w,
                       dilation_d, dilation_h, dilation_w);

    return output;
}
"""

conv3d = load_inline(
    name="conv3d",
    cpp_sources=conv3d_cpp_source,
    functions=["conv3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the convolution layer and move it to the GPU
        self.conv3d = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias).cuda()
        
        # Store the loaded HIP function
        self.conv3d_hip_func = conv3d.conv3d_hip
        
        # Extract parameters for the HIP kernel
        self.stride_d = stride if isinstance(stride, tuple) else (stride, stride, stride)[0]
        self.stride_h = stride if isinstance(stride, tuple) else (stride, stride, stride)[1]
        self.stride_w = stride if isinstance(stride, tuple) else (stride, stride, stride)[2]
        
        self.padding_d = padding if isinstance(padding, tuple) else (padding, padding, padding)[0]
        self.padding_h = padding if isinstance(padding, tuple) else (padding, padding, padding)[1]
        self.padding_w = padding if isinstance(padding, tuple) else (padding, padding, padding)[2]
        
        self.dilation_d = dilation if isinstance(dilation, tuple) else (dilation, dilation, dilation)[0]
        self.dilation_h = dilation if isinstance(dilation, tuple) else (dilation, dilation, dilation)[1]
        self.dilation_w = dilation if isinstance(dilation, tuple) else (dilation, dilation, dilation)[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Call the custom HIP convolution function
        return self.conv3d_hip_func(x, self.conv3d.weight,
                                   self.stride_d, self.stride_h, self.stride_w,
                                   self.padding_d, self.padding_h, self.padding_w,
                                   self.dilation_d, self.dilation_h, self.dilation_w)