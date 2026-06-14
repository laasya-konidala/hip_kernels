import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused LayerNorm + Self-Attention
fused_ln_sa_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for LayerNorm and Causal Self-Attention.
// It processes one token (sequence element) at a time for a specific batch element.
// This kernel takes the input tensor `x` (B, T, C), applies layer normalization,
// and then performs the self-attention mechanism for that token across all previous tokens
// in the sequence (causal mask).
__global__ void fused_ln_sa_kernel(const float* x, float* out, const float* bias,
                                   float* gamma, float* beta, float* qkv_weights,
                                   float* attn_dropout_ptr, float* c_proj_weights,
                                   float* resid_dropout_ptr, int B, int T, int C, int n_head) {
    // Each block processes one (B, T) element.
    // blockIdx.x ranges from 0 to B*T - 1.
    int bt_idx = blockIdx.x;
    int b = bt_idx / T; // Batch index
    int t = bt_idx % T; // Token index (sequence position)

    // Calculate the starting memory offset for the current batch and token.
    // Each token's data is stored contiguously.
    long long offset = (long long)b * T * C + (long long)t * C;

    // --- Layer Normalization (LN_1) ---
    // This section calculates the mean and variance for the current (b, t) token
    // across the embedding dimension (C), and then applies the layer normalization
    // using pre-trained gamma and beta parameters.

    // Shared memory for reduction (mean and variance).
    // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
    extern __shared__ float s_data[];
    float* s_mean = s_data;
    float* s_var = s_data + blockDim.x;

    // Step 1: Calculate partial sum for mean.
    float thread_partial_sum = 0.0f;
    for (int c_idx = threadIdx.x; c_idx < C; c_idx += blockDim.x) {
        thread_partial_sum += x[offset + c_idx];
    }

    s_mean[threadIdx.x] = thread_partial_sum;
    __syncthreads(); // Ensure all partial sums are written to shared memory.

    // Step 2: Perform parallel reduction in shared memory to get total sum.
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_mean[threadIdx.x] += s_mean[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction.
    }

    float mean_val;
    // Only the first thread in the block calculates the final mean and stores it.
    if (threadIdx.x == 0) {
        mean_val = s_mean[0] / C;
        s_mean[0] = mean_val; // Store the computed mean in shared memory for all threads to access.
    }
    __syncthreads(); // Ensure the mean_val is available to all threads in the block.
    mean_val = s_mean[0]; // All threads read the mean from shared memory.

    // Step 3: Calculate partial sum of squared differences for variance.
    float thread_partial_sum_sq_diff = 0.0f;
    for (int c_idx = threadIdx.x; c_idx < C; c_idx += blockDim.x) {
        float val = x[offset + c_idx];
        thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
    }

    s_var[threadIdx.x] = thread_partial_sum_sq_diff;
    __syncthreads(); // Ensure all partial sums of squared differences are written to shared memory.

    // Step 4: Perform parallel reduction in shared memory to get total sum of squared differences.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_var[threadIdx.x] += s_var[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction.
    }

    float var_val;
    // Only the first thread in the block calculates the final variance and stores it.
    if (threadIdx.x == 0) {
        var_val = s_var[0] / C;
        s_var[0] = var_val; // Store the computed variance in shared memory for all threads to access.
    }
    __syncthreads(); // Ensure the var_val is available to all threads in the block.
    var_val = s_var[0]; // All threads read the variance from shared memory.

    // Step 5: Apply layer normalization and store the normalized output.
    // The normalized output for the current (b, t) token is written to a temporary location.
    // We use the same offset as the input for simplicity, but it will be overwritten later.
    float epsilon = 1e-5f; // A small constant for numerical stability in variance
    float std_dev = sqrtf(var_val + epsilon);
    for (int c_idx = threadIdx.x; c_idx < C; c_idx += blockDim.x) {
        float val = x[offset + c_idx];
        float normalized_val = (val - mean_val) / std_dev;
        // Apply gamma and beta (element-wise scaling and shifting)
        normalized_val = normalized_val * gamma[c_idx] + beta[c_idx];
        out[offset + c_idx] = normalized_val;
    }
    __syncthreads(); // Ensure all normalized values are written to global memory before proceeding.

    // --- Self-Attention (Causal) ---
    // This section performs the self-attention mechanism for the current (b, t) token.
    // It calculates the query, key, and value vectors, computes the attention scores
    // (with causal masking), applies dropout, and then the weighted value aggregation.

    // Each token's data is stored contiguously.
    // The offset for the current token's data in the normalized output (out) tensor.
    long long norm_offset = (long long)b * T * C + (long long)t * C;

    // Calculate the starting index for the current token's QKV projection.
    // Each token's QKV is a 3C-dimensional vector.
    long long qkv_offset = (long long)b * T * 3 * C + (long long)t * 3 * C;

    // Step 1: Project the current token's data to get query (q), key (k), and value (v).
    // These projections are done using a single 3C x C matrix (qkv_weights).
    // The result is 3 vectors, each of size C.
    // We store these intermediate results in shared memory for efficient access.
    extern __shared__ float s_qkv[];
    float* s_q = s_qkv;
    float* s_k = s_qkv + C;
    float* s_v = s_qkv + 2 * C;

    // Perform the matrix-vector multiplication for QKV projection.
    // This is a (3C) x C matrix multiplied by a C-dimensional vector.
    // The result is a 3C-dimensional vector.
    // We use a simple tiled approach for the matrix multiplication.
    const int tile_dim = 32; // Tile dimension for shared memory
    __shared__ float s_qkv_weights_tile[tile_dim][tile_dim]; // Shared memory tile for qkv_weights

    // Each thread calculates a partial sum for the QKV projection.
    for (int c_idx = threadIdx.x; c_idx < 3 * C; c_idx += blockDim.x) {
        float thread_partial_sum_qkv = 0.0f;
        for (int k_idx = 0; k_idx < C; k_idx++) {
            thread_partial_sum_qkv += qkv_weights[c_idx * C + k_idx] * out[norm_offset + k_idx];
        }
        s_qkv[c_idx] = thread_partial_sum_qkv;
    }
    __syncthreads(); // Ensure all QKV projections are written to shared memory.

    // Step 2: Reshape the shared memory QKV data to separate query, key, and value.
    // The shared memory layout is [q0, q1, ..., qC-1, k0, k1, ..., kC-1, v0, v1, ..., vC-1].
    // We need to access s_q[c], s_k[c], s_v[c] for c = 0 to C-1.
    // This is already done by the previous loop and shared memory assignment.

    // Step 3: Calculate the attention scores (query @ key^T).
    // The query vector s_q (size C) is broadcast across all previous tokens.
    // The key vectors for previous tokens are stored in global memory.
    // The attention scores are stored in shared memory for reduction.
    extern __shared__ float s_att_scores[];
    // s_att_scores will have dimensions (blockDim.x, T).
    // Each row corresponds to a thread, and each column corresponds to a previous token.

    // Each thread calculates a partial sum for the attention score with each previous token.
    for (int prev_t = threadIdx.x; prev_t < t; prev_t += blockDim.x) {
        // Offset for the previous token's key data in the global memory (out tensor).
        long long prev_key_offset = (long long)b * T * C + (long long)prev_t * C;

        float thread_partial_att_score = 0.0f;
        for (int c_idx = 0; c_idx < C; c_idx++) {
            thread_partial_att_score += s_q[c_idx] * out[prev_key_offset + c_idx];
        }
        s_att_scores[threadIdx.x * T + prev_t] = thread_partial_att_score;
    }
    __syncthreads(); // Ensure all partial attention scores are written to shared memory.

    // Step 4: Apply the scaling factor (1.0 / sqrt(k.size(-1))) to the attention scores.
    // The scaling factor is 1.0 / sqrt(C // n_head), which is 1.0 / sqrt(C / n_head).
    float scaling_factor = 1.0f / sqrtf(C / (float)n_head);
    for (int prev_t = threadIdx.x; prev_t < t; prev_t += blockDim.x) {
        s_att_scores[threadIdx.x * T + prev_t] *= scaling_factor;
    }
    __syncthreads(); // Ensure all scaled attention scores are updated in shared memory.

    // Step 5: Apply causal masking.
    // The bias tensor contains 0s and -inf values for causal masking.
    // We need to add the bias value to the corresponding attention score.
    for (int prev_t = threadIdx.x; prev_t < t; prev_t += blockDim.x) {
        s_att_scores[threadIdx.x * T + prev_t] += bias[prev_t];
    }
    __syncthreads(); // Ensure all masked attention scores are updated in shared memory.

    // Step 6: Perform row-wise softmax on the attention scores.
    // Each thread processes one row (set of attention scores for a previous token).
    // We use the logsumexp trick for numerical stability.
    for (int prev_t = threadIdx.x; prev_t < t; prev_t += blockDim.x) {
        // Find the maximum value in the row for numerical stability.
        float max_val = s_att_scores[threadIdx.x * T + prev_t];
        for (int k = 1; k < t; k++) {
            max_val = fmaxf(max_val, s_att_scores[threadIdx.x * T + (prev_t + k)]);
        }

        // Calculate the sum of exponentials (denominator for softmax).
        float sum_exp = 0.0f;
        for (int k = 0; k < t; k++) {
            sum_exp += expf(s_att_scores[threadIdx.x * T + (prev_t + k)] - max_val);
        }

        // Calculate the softmax and store it back in shared memory.
        for (int k = 0; k < t; k++) {
            s_att_scores[threadIdx.x * T + (prev_t + k)] = expf(s_att_scores[threadIdx.x * T + (prev_t + k)] - max_val) / sum_exp;
        }
    }
    __syncthreads(); // Ensure all softmaxed attention scores are updated in shared memory.

    // Step 7: Apply attention dropout.
    // The dropout mask is stored in global memory (attn_dropout_ptr).
    // Each thread multiplies the attention score by the corresponding dropout value.
    for (int prev_t = threadIdx.x; prev_t < t; prev_t += blockDim.x) {
        s_att_scores[threadIdx.x * T + prev_t] *= attn_dropout_ptr[threadIdx.x * T + prev_t];
    }
    __syncthreads(); // Ensure all dropped attention scores are updated in shared memory.

    // Step 8: Calculate the weighted sum of values (attention output).
    // The attention scores (s_att_scores) are multiplied by the corresponding value vectors.
    // The result is a weighted sum of value vectors, which is the output of the attention mechanism.
    // This is stored in shared memory for reduction.
    extern __shared__ float s_y_partial[];
    // s_y_partial will have dimensions (blockDim.x, C).
    // Each row corresponds to a thread, and each column corresponds to an embedding dimension.

    // Each thread calculates a partial sum for the weighted value for each embedding dimension.
    for (int c_idx = threadIdx.x; c_idx < C; c_idx += blockDim.x) {
        float thread_partial_y_c = 0.0f;
        for (int prev_t = 0; prev_t < t; prev_t++) {
            // Offset for the previous token's value data in the global memory (out tensor).
            long long prev_val_offset = (