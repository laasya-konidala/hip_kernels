import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# --- Custom HIP Kernel for Linear Projection ---
linear_proj_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void linear_proj_kernel(const float* input, float* output, const float* weight, const float* bias, int B, int M, int N) {
    // B: batch size
    // M: input dimension (embed_dim * num_patches)
    // N: output dimension (embed_dim)

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * N;

    if (idx < total_elements) {
        int b = idx / N; // Batch index
        int n = idx % N; // Output dimension index

        float sum = 0.0f;
        for (int m = 0; m < M; ++m) {
            sum += input[b * M + m] * weight[n * M + m];
        }
        sum += bias[n];

        output[b * N + n] = sum;
    }
}

torch::Tensor linear_proj_hip(torch::Tensor input, torch::Tensor weight, torch::Tensor bias) {
    // input: (B, M)
    // weight: (N, M)
    // bias: (N,)
    // output: (B, N)

    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(weight.is_cuda(), "Weight tensor must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "Bias tensor must be on GPU");

    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(weight.is_floating_point(), "Weight tensor must be a floating-point type");
    TORCH_CHECK(bias.is_floating_point(), "Bias tensor must be a floating-point type");

    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(weight.dtype() == torch::kFloat32, "Weight tensor must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "Bias tensor must be float32");

    int B = input.size(0);
    int M = input.size(1);
    int N = weight.size(0);

    TORCH_CHECK(input.dim() == 2, "Input tensor must be 2-dimensional (B, M)");
    TORCH_CHECK(weight.dim() == 2, "Weight tensor must be 2-dimensional (N, M)");
    TORCH_CHECK(bias.dim() == 1, "Bias tensor must be 1-dimensional (N)");
    TORCH_CHECK(weight.size(1) == M, "Weight tensor's second dimension (M) must match input's second dimension");
    TORCH_CHECK(bias.size(0) == N, "Bias tensor's first dimension (N) must match weight's first dimension");

    auto output = torch::zeros({B, N}, input.options());

    const int block_size = 256;
    const int total_elements = B * N;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    linear_proj_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.data_ptr<float>(),
        B, M, N
    );

    return output;
}
"""

linear_proj = load_inline(
    name="linear_proj",
    cpp_sources=linear_proj_cpp_source,
    functions=["linear_proj_hip"],
    verbose=True,
)

# --- Custom HIP Kernel for Transformer Encoder Layer ---
# This kernel is a simplified version and assumes the input tensor is (B, 2, embed_dim)
# and performs self-attention and feedforward operations.
transformer_encoder_layer_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// --- Scaled Dot-Product Attention Kernel ---
__global__ void scaled_dot_product_attention_kernel(
    const float* query, const float* key, const float* value, float* output,
    int B, int N, int D, float scale_factor) {
    
    // B: batch size
    // N: sequence length (2 for [CLS] and one patch)
    // D: embedding dimension

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * N * D;

    if (idx < total_elements) {
        int b = idx / (N * D); // Batch index
        int n = (idx / D) % N; // Sequence index
        int d = idx % D;       // Embedding dimension index

        float sum = 0.0f;
        for (int m = 0; m < N; ++m) {
            float qk_dot = 0.0f;
            for (int dd = 0; dd < D; ++dd) {
                qk_dot += query[b * N * D + n * D + dd] * key[b * N * D + m * D + dd];
            }
            sum += expf(qk_dot * scale_factor) * value[b * N * D + m * D + d];
        }
        output[b * N * D + n * D + d] = sum;
    }
}

// --- Feedforward Network Kernel ---
// A simple element-wise ReLU followed by a linear layer.
__global__ void feedforward_kernel(
    const float* input, float* output,
    const float* ff_weight, const float* ff_bias,
    int B, int D_in, int D_out) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * D_out;

    if (idx < total_elements) {
        int b = idx / D_out; // Batch index
        int d_out = idx % D_out; // Output dimension index

        float sum = 0.0f;
        for (int d_in = 0; d_in < D_in; ++d_in) {
            sum += fmaxf(0.0f, input[b * D_in + d_in]) * ff_weight[d_out * D_in + d_in];
        }
        sum += ff_bias[d_out];
        output[b * D_out + d_out] = sum;
    }
}

torch::Tensor transformer_encoder_layer_hip(
    torch::Tensor input,
    torch::Tensor q_weight, torch::Tensor q_bias,
    torch::Tensor k_weight, torch::Tensor k_bias,
    torch::Tensor v_weight, torch::Tensor v_bias,
    torch::Tensor ff_weight, torch::Tensor ff_bias) {
    
    // input: (B, 2, D)
    // q_weight, k_weight, v_weight: (D, D)
    // q_bias, k_bias, v_bias: (D,)
    // ff_weight: (D_out, D_in)
    // ff_bias: (D_out,)

    TORCH_CHECK(input.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(q_weight.is_cuda(), "Query weight tensor must be on GPU");
    TORCH_CHECK(q_bias.is_cuda(), "Query bias tensor must be on GPU");
    TORCH_CHECK(k_weight.is_cuda(), "Key weight tensor must be on GPU");
    TORCH_CHECK(k_bias.is_cuda(), "Key bias tensor must be on GPU");
    TORCH_CHECK(v_weight.is_cuda(), "Value weight tensor must be on GPU");
    TORCH_CHECK(v_bias.is_cuda(), "Value bias tensor must be on GPU");
    TORCH_CHECK(ff_weight.is_cuda(), "Feedforward weight tensor must be on GPU");
    TORCH_CHECK(ff_bias.is_cuda(), "Feedforward bias tensor must be on GPU");

    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(q_weight.is_floating_point(), "Query weight tensor must be a floating-point type");
    TORCH_CHECK(q_bias.is_floating_point(), "Query bias tensor must be a floating-point type");
    TORCH_CHECK(k_weight.is_floating_point(), "Key weight tensor must be a floating-point type");
    TORCH_CHECK(k_bias.is_floating_point(), "Key bias tensor must be a floating-point type");
    TORCH_CHECK(v_weight.is_floating_point(), "Value weight tensor must be a floating-point type");
    TORCH_CHECK(v_bias.is_floating_point(), "Value bias tensor must be a floating-point type");
    TORCH_CHECK(ff_weight.is_floating_point(), "Feedforward weight tensor must be a floating-point type");
    TORCH_CHECK(ff_bias.is_floating_point(), "Feedforward bias tensor must be a floating-point type");

    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(q_weight.dtype() == torch::kFloat32, "Query weight tensor must be float32");
    TORCH_CHECK(q_bias.dtype() == torch::kFloat32, "Query bias tensor must be float32");
    TORCH_CHECK(k_weight.dtype() == torch::kFloat32, "Key weight tensor must be float32");
    TORCH_CHECK(k_bias.dtype() == torch::kFloat32, "Key bias tensor must be float32");
    TORCH_CHECK(v_weight.dtype() == torch::kFloat32, "Value weight tensor must be float32");
    TORCH_CHECK(v_bias.dtype() == torch::kFloat32, "Value bias tensor must be float32");
    TORCH_CHECK(ff_weight.dtype() == torch::kFloat32, "Feedforward weight tensor must be float32");
    TORCH_CHECK(ff_bias.dtype() == torch::kFloat32, "Feedforward bias tensor must be float32");

    int B = input.size(0);
    int N = input.size(1); // Sequence length (2 for [CLS] and one patch)
    int D = input.size(2); // Embedding dimension

    TORCH_CHECK(input.dim() == 3, "Input tensor must be 3-dimensional (B, N, D)");
    TORCH_CHECK(q_weight.dim() == 2, "Query weight tensor must be 2-dimensional (D, D)");
    TORCH_CHECK(q_bias.dim() == 1, "Query bias tensor must be 1-dimensional (D)");
    TORCH_CHECK(k_weight.dim() == 2, "Key weight tensor must be 2-dimensional (D, D)");
    TORCH_CHECK(k_bias.dim() == 1, "Key bias tensor must be 1-dimensional (D)");
    TORCH_CHECK(v_weight.dim() == 2, "Value weight tensor must be 2-dimensional (D, D)");
    TORCH_CHECK(v_bias.dim() == 1, "Value bias tensor must be 1-dimensional (D)");
    TORCH_CHECK(ff_weight.dim() == 2, "Feedforward weight tensor must be 2-dimensional (D_out, D_in)");
    TORCH_CHECK(ff_bias.dim() == 1, "Feedforward bias tensor must be 1-dimensional (D_out)");

    TORCH_CHECK(q_weight.size(0) == D, "Query weight tensor's first dimension must match embedding dimension D");
    TORCH_CHECK(q_weight.size(1) == D, "Query weight tensor's second dimension must match embedding dimension D");
    TORCH_CHECK(q_bias.size(0) == D, "Query bias tensor's dimension must match embedding dimension D");
    TORCH_CHECK(k_weight.size(0) == D, "Key weight tensor's first dimension must match embedding dimension D");
    TORCH_CHECK(k_weight.size(1) == D, "Key weight tensor's second dimension must match embedding dimension D");
    TORCH_CHECK(k_bias.size(0) == D, "Key bias tensor's dimension must match embedding dimension D");
    TORCH_CHECK(v_weight.size(0) == D, "Value weight tensor's first dimension must match embedding dimension D");
    TORCH_CHECK(v_weight.size(1) == D, "Value weight tensor's second dimension must match embedding dimension D");
    TORCH_CHECK(v_bias.size(0) == D, "Value bias tensor's dimension must match embedding dimension D");

    // --- 1. Self-Attention (QKV Projection and Scaled Dot-Product) ---
    // Project input to Query, Key, and Value using the provided weights and biases.
    auto query = torch::zeros_like(input);
    auto key = torch::zeros_like(input);
    auto value = torch::zeros_like(input);

    // Linear projections for Q, K, V
    // These are element-wise operations and can be fused into a single kernel for efficiency.
    for (int b = 0; b < B; ++b) {
        for (int n = 0; n < N; ++n) {
            for (int d = 0; d < D; ++d) {
                float q_val = 0.0f, k_val = 0.0f, v_val = 0.0f;
                for (int dd = 0; dd < D; ++dd) {
                    q_val += input[b][n][dd] * q_weight[d][dd];
                    k_val += input[b][n][dd] * k_weight[d][dd];
                    v_val += input[b][n][dd] * v_weight[d][dd];
                }
                q_val += q_bias[d];
                k_val += k_bias[d];
                v_val += v_bias[d];
                query[b][n][d] = q_val;
                key[b][n][d] = k_val;
                value[b][n][d] = v_val;
            }
        }
    }

    // Scaled Dot-Product Attention
    // The scale factor is typically 1/sqrt(D)
    float scale_factor = 1.0f / sqrtf(static_cast<float>(D));
    auto attention_output = torch::zeros_like(input);

    const int block_size = 256;
    const int total_elements_attention = B * N * D;
    const int num_blocks_attention = (total_elements_attention + block_size - 1) / block_size;

    scaled_dot_product_attention_kernel<<<num_blocks_attention, block_size>>>(
        query.data_ptr