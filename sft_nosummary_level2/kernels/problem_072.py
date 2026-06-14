```python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_batch_norm_avg_pool_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for ConvTranspose3d, BatchNorm3d, and two AvgPool3d layers.
// This kernel assumes NCDHW format for all tensors.
__global__ void conv_transpose_batch_norm_avg_pool_kernel(
    const float* conv_in_ptr, const float* conv_weight_ptr, const float* conv_bias_ptr,
    const float* bn_running_mean_ptr, const float* bn_running_var_ptr, float bn_eps,
    float* avg_pool_out_ptr,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size, int stride, int padding) {

    int n_idx = blockIdx.x;
    int c_idx = blockIdx.y;

    if (n_idx < N && c_idx < C_out) {
        // Strides for NCDHW format
        long long conv_in_stride_N = C_in * D_in * H_in * W_in;
        long long conv_in_stride_C = D_in * H_in * W_in;
        long long conv_out_stride_N = C_out * D_out * H_out * W_out;
        long long conv_out_stride_C = D_out * H_out * W_out;

        // Output tensor for ConvTranspose3d (before BN and AvgPool)
        float* conv_out_ptr = (float*)malloc(D_out * H_out * W_out * sizeof(float));
        if (!conv_out_ptr) {
            printf("Memory allocation failed for conv_out_ptr\\n");
            return;
        }

        // Perform ConvTranspose3d for the current (n_idx, c_idx) slice
        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    float sum = 0.0f;
                    if (c_idx < C_in) { // Only process valid channels for bias addition
                        sum += conv_bias_ptr[c_idx];
                    }
                    for (int k_d = 0; k_d < kernel_size; ++k_d) {
                        for (int k_h = 0; k_h < kernel_size; ++k_h) {
                            for (int k_w = 0; k_w < kernel_size; ++k_w) {
                                int d_in = d_out * stride - padding + k_d;
                                int h_in = h_out * stride - padding + k_h;
                                int w_in = w_out * stride - padding + k_w;

                                if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                                    long long input_idx = n_idx * conv_in_stride_N + c_idx * conv_in_stride_C +
                                                        d_in * H_in * W_in + h_in * W_in + w_in;
                                    long long weight_idx = c_idx * C_out * kernel_size * kernel_size * kernel_size +
                                                         k_d * C_out * kernel_size * kernel_size +
                                                         k_h * C_out * kernel_size +
                                                         k_w * C_out + c_idx;
                                    sum += conv_in_ptr[input_idx] * conv_weight_ptr[weight_idx];
                                }
                            }
                        }
                    }
                    long long output_idx = n_idx * conv_out_stride_N + c_idx * conv_out_stride_C +
                                            d_out * H_out * W_out + h_out * W_out + w_out;
                    conv_out_ptr[output_idx] = sum;
                }
            }
        }

        // BatchNorm3d parameters
        float bn_mean = bn_running_mean_ptr[c_idx];
        float bn_var = bn_running_var_ptr[c_idx];
        float bn_std_inv = 1.0f / sqrtf(bn_var + bn_eps);

        // Apply BatchNorm3d to the current channel slice
        for (int d_out = 0; d_out < D_out; ++d_out) {
            for (int h_out = 0; h_out < H_out; ++h_out) {
                for (int w_out = 0; w_out < W_out; ++w_out) {
                    long long output_idx = n_idx * conv_out_stride_N + c_idx * conv_out_stride_C +
                                            d_out * H_out * W_out + h_out * W_out + w_out;
                    float val = conv_out_ptr[output_idx];
                    conv_out_ptr[output_idx] = (val - bn_mean) * bn_std_inv;
                }
            }
        }

        // AvgPool3d parameters (kernel_size=2, stride=2, padding=0)
        int D_avg_out = D_out / 2;
        int H_avg_out = H_out / 2;
        int W_avg_out = W_out / 2;

        // Apply first AvgPool3d (kernel_size=2, stride=2, padding=0)
        float* avg_pool1_out_ptr = (float*)malloc(D_avg_out * H_avg_out * W_avg_out * sizeof(float));
        if (!avg_pool1_out_ptr) {
            printf("Memory allocation failed for avg_pool1_out_ptr\\n");
            free(conv_out_ptr);
            return;
        }

        for (int d_avg_out = 0; d_avg_out < D_avg_out; ++d_avg_out) {
            for (int h_avg_out = 0; h_avg_out < H_avg_out; ++h_avg_out) {
                for (int w_avg_out = 0; w_avg_out < W_avg_out; ++w_avg_out) {
                    float sum = 0.0f;
                    for (int k_d = 0; k_d < 2; ++k_d) {
                        for (int k_h = 0; k_h < 2; ++k_h) {
                            for (int k_w = 0; k_w < 2; ++k_w) {
                                int d_in = d_avg_out * 2 + k_d;
                                int h_in = h_avg_out * 2 + k_h;
                                int w_in = w_avg_out * 2 + k_w;
                                long long input_idx = n_idx * conv_out_stride_N + c_idx * conv_out_stride_C +
                                                    d_in * H_out * W_out + h_in * W_out + w_in;
                                sum += conv_out_ptr[input_idx];
                            }
                        }
                    }
                    long long output_idx = n_idx * D_avg_out * H_avg_out * W_avg_out +
                                            d_avg_out * H_avg_out * W_avg_out + h_avg_out * W_avg_out + w_avg_out;
                    avg_pool1_out_ptr[output_idx] = sum / 8.0f;
                }
            }
        }

        // Apply second AvgPool3d (kernel_size=2, stride=2, padding=0)
        for (int d_avg_out = 0; d_avg_out < D_avg_out; ++d_avg_out) {
            for (int h_avg_out = 0; h_avg_out < H_avg_out; ++h_avg_out) {
                for (int w_avg_out = 0; w_avg_out < W_avg_out; ++w_avg_out) {
                    float sum = 0.0f;
                    for (int k_d = 0; k_d < 2; ++k_d) {
                        for (int k_h = 0; k_h < 2; ++k_h) {
                            for (int k_w = 0; k_w < 2; ++k_w) {
                                int d_in = d_avg_out * 2 + k_d;
                                int h_in = h_avg_out * 2 + k_h;
                                int w_in = w_avg_out * 2 + k_w;
                                long long input_idx = n_idx * D_avg_out * H_avg_out * W_avg_out +
                                                    d_avg_out * H_avg_out * W_avg_out + h_avg_out * W_avg_out + w_avg_out;
                                sum += avg_pool1_out_ptr[input_idx];
                            }
                        }
                    }
                    long long output_idx = n_idx * D_avg_out * H_avg_out * W_avg_out +
                                            d_avg_out * H_avg_out * W_avg_out + h_avg_out * W_avg_out + w_avg_out;
                    avg_pool_out_ptr[output_idx] = sum / 8.0f;
                }
            }
        }

        free(conv_out_ptr);
        free(avg_pool1_out_ptr);
    }
}

torch::Tensor conv_transpose_batch_norm_avg_pool_hip(
    torch::Tensor conv_in, torch::Tensor conv_weight, torch::Tensor conv_bias,
    torch::Tensor bn_running_mean, torch::Tensor bn_running_var, float bn_eps) {

    // Input validation
    TORCH_CHECK(conv_in.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(conv_weight.is_cuda(), "Weight tensor must be on GPU");
    TORCH_CHECK(conv_bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(bn_running_mean.is_cuda(), "BatchNorm running mean must be on GPU");
    TORCH_CHECK(bn_running_var.is_cuda(), "BatchNorm running var must be on GPU");

    TORCH_CHECK(conv_in.is_floating_point(), "Input tensor must be floating-point");
    TORCH_CHECK(conv_weight.is_floating_point(), "Weight tensor must be floating-point");
    TORCH_CHECK(conv_bias.is_floating_point(), "Bias tensor must be floating-point");
    TORCH_CHECK(bn_running_mean.is_floating_point(), "BatchNorm running mean must be floating-point");
    TORCH_CHECK(bn_running_var.is_floating_point(), "BatchNorm running var must be floating-point");

    TORCH_CHECK(conv_in.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(conv_weight.dtype() == torch::kFloat32, "Weight tensor must be float32");
    TORCH_CHECK(conv_bias.dtype() == torch::kFloat32, "Bias tensor must be float32");
    TORCH_CHECK(bn_running_mean.dtype() == torch::kFloat32, "BatchNorm running mean must be float32");
    TORCH_CHECK(bn_running_var.dtype() == torch::kFloat32, "BatchNorm running var must be float32");

    TORCH_CHECK(conv_in.dim() == 5, "Input tensor must be 5-dimensional (N, C, D, H, W)");
    TORCH_CHECK(conv_weight.dim() == 5, "Weight tensor must be 5-dimensional (C_out, C_in, K_D, K_H, K_W)");
    TORCH_CHECK(conv_bias.dim() == 1, "Bias tensor must be 1-dimensional (C_out)");
    TORCH_CHECK(bn_running_mean.dim() == 1, "BatchNorm running mean must be 1-dimensional (C_out)");
    TORCH_CHECK(bn_running_var.dim() == 1, "BatchNorm running var must be 1-dimensional (C_out)");

    // Get dimensions from input tensors
    int N = conv_in.size(0);
    int C_in = conv_in.size(1);
    int D_in = conv_in.size(2);
    int H_in = conv_in.size(3);
    int W_in = conv_in.size(4);

    int C_out = conv_weight.size(0);
    int kernel_size = conv_weight.size(2); // Assuming cubic kernel for simplicity
    int stride = conv_transpose.stride()[0]; // Assuming same stride for all dimensions
    int padding = conv_transpose.padding()[0]; // Assuming same padding for all dimensions

    // Calculate output dimensions for ConvTranspose3d
    int D_out = (D_in - 1) * stride - 2 * padding + kernel_size;
    int H_out = (H_in - 1) * stride - 2 * padding + kernel_size;
    int W_out = (W_in - 1) * stride - 2 * padding + kernel_size;

    // Create an empty output tensor for AvgPool3d (final output)
    auto avg_pool_out = torch::empty({N, C_out, D_out / 4, H_out / 4, W_out / 4}, conv_in.options());

    // Launch the fused kernel
    const int block_size_x = 256; // Block size for N dimension
    const int block_size_y = 32;  // Block size for C_out dimension

    const int num_blocks_x = N;
    const int num_blocks_y = C_out;

    hipLaunchKernelGGL(conv_transpose_batch_norm_avg_pool_kernel,
                       dim3(num_blocks_x, num_blocks_y),
                       dim3(block_size_x, block_size_y),
                       0, 0, // No shared memory, default stream
                       conv_in.data_ptr<float>(),
                       conv_weight.data_ptr<float>(),
                       conv_bias.data_ptr<float>(),
                       bn_running_mean.data_ptr<float>(),
                       bn_running_var.data_ptr<float>(),
                       bn_eps,
                       avg_pool_out.data_ptr<float>(),
                       N, C_in, D_in, H_in, W_in,
                       C_out, D_out, H_out, W_out,
                       kernel_size, stride, padding);

    return avg_pool_out;
}
"""

# Load the fused kernel
conv_transpose_batch_norm_avg_pool = load_inline(
    name="conv_transpose_batch_norm_avg_pool",
    cpp_sources=conv_transpose_batch_norm_avg_pool_cpp_source,
    functions=["conv_transpose_batch_norm_avg_pool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        # Initialize the batch norm layer and move it to the GPU
        self.batch_norm =