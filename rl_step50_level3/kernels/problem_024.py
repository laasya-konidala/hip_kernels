import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused MBConv block (excluding Squeeze and Excitation)
mbconv_fused_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

// Fused kernel for the MBConv block, excluding Squeeze and Excitation.
// This kernel takes an input tensor, applies an optional expansion phase,
// a depthwise convolution, and the final output phase, all in a single pass.
// It also handles the element-wise multiplication with the Squeeze and Excitation
// output, which is pre-computed and provided as an additional input.
__global__ void mbconv_fused_kernel(
    const float* input,
    const float* se_output,
    float* output,
    int N, int C_in, int H_in, int W_in,
    int C_out, int H_out, int W_out,
    int expand_ratio,
    int stride,
    const float* conv1_weights,
    const float* conv1_bn_weights,
    const float* conv1_bn_biases,
    const float* conv1_bn_running_mean,
    const float* conv1_bn_running_var,
    const float* conv2_weights,
    const float* conv2_bn_weights,
    const float* conv2_bn_biases,
    const float* conv2_bn_running_mean,
    const float* conv2_bn_running_var,
    const float* conv_final_weights,
    const float* conv_final_bn_weights,
    const float* conv_final_bn_biases,
    const float* conv_final_bn_running_mean,
    const float* conv_final_bn_running_var,
    float epsilon,
    int block_size_x, int block_size_y, int block_size_z) {

    // Calculate global thread ID in 3D space
    int idx_x = blockIdx.x * block_size_x + threadIdx.x;
    int idx_y = blockIdx.y * block_size_y + threadIdx.y;
    int idx_z = blockIdx.z * block_size_z + threadIdx.z;

    // Check bounds for output tensor
    if (idx_x < W_out && idx_y < H_out && idx_z < C_out) {
        // Map 3D output index to flattened index
        int out_idx = idx_z * (H_out * W_out) + idx_y * W_out + idx_x;

        // Initialize accumulator for the final output channel
        float acc = 0.0f;

        // --- Expansion Phase (if expand_ratio != 1) ---
        if (expand_ratio != 1) {
            int C_exp = C_in * expand_ratio;
            float* expanded_tensor = (float*)malloc(C_exp * H_in * W_in * sizeof(float));
            float* expanded_bn_output = (float*)malloc(C_exp * H_in * W_in * sizeof(float));

            // Perform 1x1 convolution (input C_in -> expanded C_exp)
            for (int c_in = 0; c_in < C_in; ++c_in) {
                for (int c_exp = 0; c_exp < C_exp; ++c_exp) {
                    // Calculate weight index for conv1_weights (C_out, C_in, 1, 1)
                    int weight_idx = c_exp * C_in + c_in;
                    float weight_val = conv1_weights[weight_idx];

                    // Calculate input index for the current channel (N, C, H, W)
                    int input_idx = c_in * (H_in * W_in) + idx_y * W_in + idx_x;
                    acc += input[input_idx] * weight_val;
                }
            }

            // Apply BatchNorm to the expanded tensor
            for (int c_exp = 0; c_exp < C_exp; ++c_exp) {
                // Calculate BN index (C)
                int bn_idx = c_exp;
                float gamma = conv1_bn_weights[bn_idx];
                float beta = conv1_bn_biases[bn_idx];
                float mean = conv1_bn_running_mean[bn_idx];
                float var = conv1_bn_running_var[bn_idx];

                // Calculate expanded_tensor index (C, H, W)
                int expanded_idx = c_exp * (H_in * W_in) + idx_y * W_in + idx_x;
                float val = expanded_tensor[expanded_idx];
                expanded_bn_output[expanded_idx] = gamma * ((val - mean) / sqrtf(var + epsilon)) + beta;
            }

            // Use the expanded_bn_output for the subsequent depthwise convolution
            input = expanded_bn_output;
            C_in = C_exp;
        }

        // --- Depthwise Convolution ---
        // The depthwise convolution has groups=C_in, so it's effectively a series of 3x3 convs
        // with stride and padding, one for each input channel.
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Calculate weight index for conv2_weights (C_out, C_in, 3, 3)
            // Since groups=C_in, the weight tensor is (C_in, 1, 3, 3)
            int weight_idx_base = c_in * 9; // 3*3 = 9
            float weight_val[9]; // Store 3x3 weights for the current channel
            for (int k = 0; k < 9; ++k) {
                weight_val[k] = conv2_weights[weight_idx_base + k];
            }

            // Calculate input index for the current channel (N, C, H, W)
            int input_idx_base = c_in * (H_in * W_in);
            // Perform 3x3 depthwise convolution (with stride and padding)
            // The output spatial dimensions are H_out, W_out.
            // For each output pixel (idx_y, idx_x), we need to access a 3x3 window
            // from the input tensor, taking into account the stride.
            int input_h_start = idx_y * stride;
            int input_w_start = idx_x * stride;
            float sum = 0.0f;
            for (int kh = 0; kh < 3; ++kh) {
                for (int kw = 0; kw < 3; ++kw) {
                    int input_h = input_h_start + kh;
                    int input_w = input_w_start + kw;
                    // Check bounds for input (with implicit padding)
                    if (input_h >= 0 && input_h < H_in && input_w >= 0 && input_w < W_in) {
                        int input_idx = input_idx_base + input_h * W_in + input_w;
                        sum += input[input_idx] * weight_val[kh * 3 + kw];
                    }
                }
            }
            acc += sum;
        }

        // Apply BatchNorm to the depthwise convolution output
        float* depthwise_bn_output = (float*)malloc(C_in * H_out * W_out * sizeof(float));
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Calculate BN index (C)
            int bn_idx = c_in;
            float gamma = conv2_bn_weights[bn_idx];
            float beta = conv2_bn_biases[bn_idx];
            float mean = conv2_bn_running_mean[bn_idx];
            float var = conv2_bn_running_var[bn_idx];

            // Calculate depthwise output index (C, H, W)
            int depthwise_idx = c_in * (H_out * W_out) + idx_y * W_out + idx_x;
            float val = acc; // Use the accumulated value from depthwise conv
            depthwise_bn_output[depthwise_idx] = gamma * ((val - mean) / sqrtf(var + epsilon)) + beta;
        }

        // Use the depthwise_bn_output for the final 1x1 convolution
        input = depthwise_bn_output;
        C_in = C_in; // No change in channels for the final 1x1 conv

        // --- Final 1x1 Convolution ---
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int c_out = 0; c_out < C_out; ++c_out) {
                // Calculate weight index for conv_final_weights (C_out, C_in, 1, 1)
                int weight_idx = c_out * C_in + c_in;
                float weight_val = conv_final_weights[weight_idx];

                // Calculate input index for the current channel (N, C, H, W)
                int input_idx = c_in * (H_out * W_out) + idx_y * W_out + idx_x;
                acc += input[input_idx] * weight_val;
            }
        }

        // Apply BatchNorm to the final convolution output
        float* final_bn_output = (float*)malloc(C_out * H_out * W_out * sizeof(float));
        for (int c_out = 0; c_out < C_out; ++c_out) {
            // Calculate BN index (C)
            int bn_idx = c_out;
            float gamma = conv_final_bn_weights[bn_idx];
            float beta = conv_final_bn_biases[bn_idx];
            float mean = conv_final_bn_running_mean[bn_idx];
            float var = conv_final_bn_running_var[bn_idx];

            // Calculate final output index (C, H, W)
            int final_idx = c_out * (H_out * W_out) + idx_y * W_out + idx_x;
            float val = acc; // Use the accumulated value from final conv
            final_bn_output[final_idx] = gamma * ((val - mean) / sqrtf(var + epsilon)) + beta;
        }

        // --- Squeeze and Excitation Multiplication ---
        // The Squeeze and Excitation output is a (C_out, 1, 1) tensor.
        // It needs to be broadcasted across the spatial dimensions (H, W)
        // and then multiplied element-wise with the final BN output.
        for (int c_out = 0; c_out < C_out; ++c_out) {
            // Calculate SE output index (C)
            int se_idx = c_out;
            float se_val = se_output[se_idx];

            // Calculate final BN output index (C, H, W)
            int final_bn_idx = c_out * (H_out * W_out) + idx_y * W_out + idx_x;
            acc = final_bn_output[final_bn_idx] * se_val;
        }

        // Store the final result in the output tensor
        output[out_idx] = acc;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor mbconv_fused_hip(
    torch::Tensor input,
    torch::Tensor se_output,
    int expand_ratio,
    int stride,
    torch::Tensor conv1_weights,
    torch::Tensor conv1_bn_weights,
    torch::Tensor conv1_bn_biases,
    torch::Tensor conv1_bn_running_mean,
    torch::Tensor conv1_bn_running_var,
    torch::Tensor conv2_weights,
    torch::Tensor conv2_bn_weights,
    torch::Tensor conv2_bn_biases,
    torch::Tensor conv2_bn_running_mean,
    torch::Tensor conv2_bn_running_var,
    torch::Tensor conv_final_weights,
    torch::Tensor conv_final_bn_weights,
    torch::Tensor conv_final_bn_biases,
    torch::Tensor conv_final_bn_running_mean,
    torch::Tensor conv_final_bn_running_var,
    float epsilon) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    se_output = se_output.contiguous();
    conv1_weights = conv1_weights.contiguous();
    conv1_bn_weights = conv1_bn_weights.contiguous();
    conv1_bn_biases = conv1_bn_biases.contiguous();
    conv1_bn_running_mean = conv1_bn_running_mean.contiguous();
    conv1_bn_running_var = conv1_bn_running_var.contiguous();
    conv2_weights = conv2_weights.contiguous();
    conv2_bn_weights = conv2_bn_weights.contiguous();
    conv2_bn_biases = conv2_bn_biases.contiguous();
    conv2_bn_running_mean = conv2_bn_running_mean.contiguous();
    conv2_bn_running_var = conv2_bn_running_var.contiguous();
    conv_final_weights = conv_final_weights.contiguous();
    conv_final_bn_weights = conv_final_bn_weights.contiguous();
    conv_final_bn_biases = conv_final_bn_biases.contiguous();
    conv_final_bn_running_mean = conv_final_bn_running_mean.contiguous();
    conv_final_bn_running_var = conv_final_bn_running_var.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    // Get dimensions from the Squeeze and Excitation output
    int C_out_se = se_output.size(0); // This should match C_out of the final 1x1 conv

    // Get dimensions from the final 1x1 convolution weights
    int C_out_final = conv_final_weights.size(0);

    // Output dimensions are the same as the input for the final 1x1 conv
    int H_out = H_in;
    int W_out = W_in;

    // Create the output tensor with the same options (dtype, device) as the input
    auto output = torch::zeros({N, C_out_final, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    // Using a 3D block of 4x4x4 threads (64 threads per block) is a common optimization
    const int block_size_x = 4;
    const int block_size_y = 4;
    const int block_size_z = 4;
    dim3 block_dim(block_size_x, block_size_y, block_size_z);

    // Calculate grid dimensions to cover the entire output tensor
    dim3 grid_dim(
        (W_out + block_size_x - 1) / block_size_x,
        (H_out + block_size_y - 1) / block_size_y,
        (C_out_final + block_size_z - 1) / block_size_z
    );

    // Launch the HIP