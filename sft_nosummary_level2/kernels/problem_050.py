import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_scale_avgpool_biasadd_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void fused_conv_transpose_scale_avgpool_biasadd_scale_kernel(
    const float* conv_out_ptr, int C_out, int D_out, int H_out, int W_out,
    const float* scale1_ptr, float* avgpool_out_ptr,
    const float* bias_ptr, int C_bias,
    const float* scale2_ptr, float* final_out_ptr,
    float scale_factor, int pool_size) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_avgpool_out = C_out * D_out / pool_size * H_out / pool_size * W_out / pool_size;

    if (idx < total_elements_avgpool_out) {
        // Calculate NCDHW indices for avgpool_out_ptr
        int w_out_idx = idx % (W_out / pool_size);
        int h_out_idx = (idx / (W_out / pool_size)) % (H_out / pool_size);
        int d_out_idx = (idx / ((W_out / pool_size) * (H_out / pool_size))) % (D_out / pool_size);
        int c_out_idx = idx / ((W_out / pool_size) * (H_out / pool_size) * (D_out / pool_size));

        float sum_val = 0.0f;
        int elements_in_pool = 0;
        // Iterate over the kernel for AvgPool3d(kernel_size=2)
        for (int dd = 0; dd < pool_size; ++dd) {
            for (int hh = 0; hh < pool_size; ++hh) {
                for (int ww = 0; ww < pool_size; ++ww) {
                    int current_d = d_out_idx * pool_size + dd;
                    int current_h = h_out_idx * pool_size + hh;
                    int current_w = w_out_idx * pool_size + ww;
                    if (current_d < D_out && current_h < H_out && current_w < W_out) {
                        int conv_flat_idx = c_out_idx * D_out * H_out * W_out +
                                            current_d * H_out * W_out +
                                            current_h * W_out +
                                            current_w;
                        sum_val += conv_out_ptr[conv_flat_idx] * scale1_ptr[0];
                        elements_in_pool++;
                    }
                }
            }
        }
        avgpool_out_ptr[idx] = sum_val / elements_in_pool;

        // Calculate NCDHW indices for final_out_ptr
        int w_final_idx = w_out_idx;
        int h_final_idx = h_out_idx;
        int d_final_idx = d_out_idx;
        int c_final_idx = c_out_idx;

        int final_flat_idx = c_final_idx * D_out / pool_size * H_out / pool_size * W_out / pool_size +
                            d_final_idx * H_out / pool_size * W_out / pool_size +
                            h_final_idx * W_out / pool_size +
                            w_final_idx;

        float bias_val = (c_final_idx < C_bias) ? bias_ptr[c_final_idx] : 0.0f;
        final_out_ptr[final_flat_idx] = (avgpool_out_ptr[idx] + bias_val) * scale2_ptr[0];
    }
}

torch::Tensor fused_conv_transpose_scale_avgpool_biasadd_scale_hip(
    torch::Tensor conv_out, float scale1_val, torch::Tensor bias, float scale2_val) {

    // Get dimensions from conv_out tensor
    int N = conv_out.size(0);
    int C_out = conv_out.size(1);
    int D_out = conv_out.size(2);
    int H_out = conv_out.size(3);
    int W_out = conv_out.size(4);

    // Create output tensors for AvgPool3d and final output
    int pool_size = 2;
    auto avgpool_out = torch::empty({N, C_out, D_out / pool_size, H_out / pool_size, W_out / pool_size}, conv_out.options());
    auto final_out = torch::empty({N, C_out, D_out / pool_size, H_out / pool_size, W_out / pool_size}, conv_out.options());

    // Prepare parameters for the kernel launch
    const int block_size = 256;
    int total_elements_avgpool_out = C_out * D_out / pool_size * H_out / pool_size * W_out / pool_size;
    const int num_blocks = (total_elements_avgpool_out + block_size - 1) / block_size;

    // Launch the fused kernel
    hipLaunchKernelGGL(fused_conv_transpose_scale_avgpool_biasadd_scale_kernel,
                       dim3(num_blocks), dim3(block_size), 0, 0,
                       conv_out.data_ptr<float>(), C_out, D_out, H_out, W_out,
                       &scale1_val, avgpool_out.data_ptr<float>(),
                       bias.data_ptr<float>(), bias.size(0),
                       &scale2_val, final_out.data_ptr<float>(),
                       1.0f / (pool_size * pool_size * pool_size), pool_size);

    return final_out;
}
"""

fused_ops = load_inline(
    name="fused_conv_transpose_scale_avgpool_biasadd_scale",
    cpp_sources=conv_transpose_scale_avgpool_biasadd_scale_cpp_source,
    functions=["fused_conv_transpose_scale_avgpool_biasadd_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)
        self.scale1 = nn.Parameter(torch.tensor(scale1))
        self.avg_pool = nn.AvgPool3d(kernel_size=2)
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.scale2 = nn.Parameter(torch.tensor(scale2))
        self.fused_ops = fused_ops

    def forward(self, x):
        # Perform ConvTranspose3d
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for scaling, AvgPool3d, bias addition, and final scaling
        return self.fused_ops.fused_conv_transpose_scale_avgpool_biasadd_scale_hip(
            x, self.scale1.item(), self.bias, self.scale2.item()
        )