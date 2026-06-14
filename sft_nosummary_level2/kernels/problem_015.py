```python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_batch_norm_subtract_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaf

// Fused kernel for ConvTranspose3d, BatchNorm3d, and channel-wise mean subtraction.
// This kernel performs the following operations in a single pass:
// 1. ConvTranspose3d (assuming default parameters for dilation, output_padding)
// 2. BatchNorm3d (using pre-computed running_mean, running_var, gamma, beta)
// 3. Subtract the channel-wise mean along the spatial dimensions (D, H, W)
//
// Input tensor `input` is assumed to be NCDHW format.
// Output tensor `output` is also NCDHW format.
__global__ void conv_transpose_batch_norm_subtract_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int K_d, int K_h, int K_w,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w) {

    // Each thread processes one output element (N, C_out, D_out, H_out, W_out)
    int total_output_elements = N * C_out * D_out * H_out * W_out;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_output_elements) {
        // Decompose the linear index 'idx' into NCDHW coordinates for the output tensor
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int d_out = (idx / (W_out * H_out)) % D_out;
        int c_out = (idx / (W_out * H_out * D_out)) % C_out;
        int n = idx / (W_out * H_out * D_out * C_out);

        // --- Step 1: Perform ConvTranspose3d ---
        // Initialize sum for dot product
        float sum = 0.0f;
        // Loop over input channels (C_in)
        for (int c_in = 0; c_in < C_in; ++c_in) {
            // Loop over kernel dimensions (K_d, K_h, K_w)
            for (int k_d = 0; k_d < K_d; ++k_d) {
                for (int k_h = 0; k_h < K_h; ++k_h) {
                    for (int k_w = 0; k_w < K_w; ++k_w) {
                        // Calculate corresponding input spatial coordinates using transposed convolution formula:
                        // input_dim = (output_dim - 1) * stride - padding + kernel_dim
                        int d_in_calc = d_out * S_d - P_d + k_d;
                        int h_in_calc = h_out * S_h - P_h + k_h;
                        int w_in_calc = w_out * S_w - P_w + k_w;

                        // Check bounds for input tensor
                        if (d_in_calc >= 0 && d_in_calc < D_in &&
                            h_in_calc >= 0 && h_in_calc < H_in &&
                            w_in_calc >= 0 && w_in_calc < W_in) {
                            // Access input[n, c_in, d_in_calc, h_in_calc, w_in_calc]
                            int input_idx = n * C_in * D_in * H_in * W_in +
                                            c_in * D_in * H_in * W_in +
                                            d_in_calc * H_in * W_in +
                                            h_in_calc * W_in +
                                            w_in_calc;

                            // Access weight[c_out, c_in, k_d, k_h, k_w]
                            int weight_idx = c_out * C_in * K_d * K_h * K_w +
                                             c_in * K_d * K_h * K_w +
                                             k_d * K_h * K_w +
                                             k_h * K_w +
                                             k_w;

                            sum = fmaf(input[input_idx], weight[weight_idx], sum);
                        }
                    }
                }
            }
        }

        // Add bias if present
        if (bias != nullptr) {
            sum += bias[c_out];
        }

        // Store intermediate result from ConvTranspose3d
        output[idx] = sum;
    }
}

// Fused kernel for BatchNorm3d and channel-wise mean subtraction.
// This kernel assumes the input tensor has already been processed by ConvTranspose3d.
__global__ void batch_norm_subtract_kernel(
    const float* input,
    const float* running_mean,
    const float* running_var,
    const float* gamma,
    const float* beta,
    float* output,
    int N, int C, int D, int H, int W) {

    // Each thread processes one output element (N, C, D, H, W)
    int total_output_elements = N * C * D * H * W;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_output_elements) {
        // Decompose the linear index 'idx' into NCDHW coordinates
        int w = idx % W;
        int h = (idx / W) % H;
        int d = (idx / (W * H)) % D;
        int c = (idx / (W * H * D)) % C;
        int n = idx / (W * H * D * C);

        // --- Step 2: Perform BatchNorm3d ---
        // Access input[n, c, d, h, w]
        int input_idx = n * C * D * H * W +
                        c * D * H * W +
                        d * H * W +
                        h * W +
                        w;

        float x = input[input_idx];

        // BatchNorm3d formula: y = gamma * ((x - running_mean) / sqrt(running_var + epsilon)) + beta
        // Assuming a default epsilon of 1e-5 for BatchNorm3d
        const float epsilon = 1e-5f;
        float normalized_x = (x - running_mean[c]) / sqrtf(running_var[c] + epsilon);
        float batch_normalized_x = gamma[c] * normalized_x + beta[c];

        // Store intermediate result from BatchNorm3d
        output[idx] = batch_normalized_x;
    }
}

// Fused kernel for subtracting channel-wise mean along spatial dimensions (D, H, W).
// This kernel assumes the input tensor has already been processed by BatchNorm3d.
__global__ void subtract_channel_mean_kernel(
    const float* input,
    float* output,
    int N, int C, int D, int H, int W) {

    // Each thread processes one channel (N, C)
    int total_channels = N * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_channels) {
        // Decompose the linear index 'idx' into NC coordinates
        int c = idx % C;
        int n = idx / C;

        // Calculate the total number of elements per channel slice (D * H * W)
        int spatial_elements_per_channel = D * H * W;

        // --- Step 3: Calculate channel-wise mean along spatial dimensions ---
        // Use parallel reduction to calculate the sum for the current channel
        float thread_partial_sum = 0.0f;
        for (int i = threadIdx.x; i < spatial_elements_per_channel; i += blockDim.x) {
            // Access input[n, c, d, h, w] where d, h, w are implicitly looped through by 'i'
            int input_idx = n * C * D * H * W +
                            c * D * H * W +
                            i; // 'i' directly indexes elements within the channel slice
            thread_partial_sum += input[input_idx];
        }

        // Use shared memory for reduction within the block
        extern __shared__ float s_data[];
        s_data[threadIdx.x] = thread_partial_sum;
        __syncthreads();

        // Perform parallel reduction in shared memory
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Only the first thread in the block calculates the final mean and stores it
        float channel_mean = 0.0f;
        if (threadIdx.x == 0) {
            channel_mean = s_data[0] / spatial_elements_per_channel;
            // Store the calculated mean in a temporary location for all threads to access
            s_data[0] = channel_mean;
        }
        __syncthreads(); // Ensure the mean is available to all threads in the block

        // All threads read the channel mean and perform subtraction
        channel_mean = s_data[0]; // Read the stored mean

        // --- Step 4: Subtract the calculated mean from each element in the current channel ---
        for (int i = threadIdx.x; i < spatial_elements_per_channel; i += blockDim.x) {
            int output_idx = n * C * D * H * W +
                             c * D * H * W +
                             i; // 'i' directly indexes elements within the channel slice
            output[output_idx] = input[output_idx] - channel_mean;
        }
    }
}

// PyTorch wrapper function for the fused kernel
torch::Tensor conv_transpose_batch_norm_subtract_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int K_d, int K_h, int K_w,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w) {

    // Basic checks for tensor properties
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");
    TORCH_CHECK(running_mean.is_cuda(), "Running mean tensor must be on GPU");
    TORCH_CHECK(running_var.is_cuda(), "Running var tensor must be on GPU");
    TORCH_CHECK(gamma.is_cuda(), "Gamma tensor must be on GPU");
    TORCH_CHECK(beta.is_cuda(), "Beta tensor must be on GPU");

    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(weight.is_floating_point(), "Weight tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");
    TORCH_CHECK(running_mean.is_floating_point(), "Running mean tensor must be a floating-point type");
    TORCH_CHECK(running_var.is_floating_point(), "Running var tensor must be a floating-point type");
    TORCH_CHECK(gamma.is_floating_point(), "Gamma tensor must be a floating-point type");
    TORCH_CHECK(beta.is_floating_point(), "Beta tensor must be a floating-point type");

    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");
    TORCH_CHECK(running_mean.dtype() == torch::kFloat32, "Running mean tensor must be float32");
    TORCH_CHECK(running_var.dtype() == torch::kFloat32, "Running var tensor must be float32");
    TORCH_CHECK(gamma.dtype() == torch::kFloat32, "Gamma tensor must be float32");
    TORCH_CHECK(beta.dtype() == torch::kFloat32, "Beta tensor must be float32");

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0); // Output channels for ConvTranspose3d
    int D_out, H_out, W_out;

    // Calculate output dimensions for ConvTranspose3d
    // Using the formula: output_dim = (input_dim - 1) * stride + kernel_size - 2 * padding
    D_out = (D_in - 1) * S_d + K_d - 2 * P_d;
    H_out = (H_in - 1) * S_h + K_h - 2 * P_h;
    W_out = (W_in - 1) * S_w + K_w - 2 * P_w;

    // Create an empty output tensor for ConvTranspose3d
    auto conv_transpose_output = torch::empty({N, C_out, D_out, H_out, W_out}, input.options());

    // Launch the first kernel for ConvTranspose3d
    const int block_size_conv_transpose = 256;
    const int total_elements_conv_transpose = N * C_out * D_out * H_out * W_out;
    const int num_blocks_conv_transpose = (total_elements_conv_transpose + block_size_conv_transpose - 1) / block_size_conv_transpose;

    hipLaunchKernelGGL(conv_transpose_batch_norm_subtract_kernel,
                       dim3(num_blocks_conv_transpose),
                       dim3(block_size_conv_transpose),
                       0, // No shared memory needed for this kernel
                       0, // Stream 0 (default stream)
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       bias.data