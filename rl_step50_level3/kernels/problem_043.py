import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for masked self-attention
masked_self_attention_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>
#include <float.h> // For -FLT_MAX

// HIP kernel for masked self-attention
// This kernel computes the attention scores, applies a causal mask,
// and then performs the weighted sum to produce the output.
__global__ void masked_self_attention_kernel(
    const float* q_ptr, const float* k_ptr, const float* v_ptr, float* out_ptr,
    const float* bias_ptr, float* softmax_denom_ptr,
    int B, int nh, int T, int hs) {

    // Calculate global thread ID
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the output tensor
    int total_output_elements = B * nh * T * hs;

    if (idx < total_output_elements) {
        // Decompose the flattened index 'idx' into its B, nh, T, hs components
        // These calculations assume row-major (C-style) indexing for a 4D tensor
        // flattened as (B, nh, T, hs).
        int hs_idx = idx % hs;
        int T_idx = (idx / hs) % T;
        int nh_idx = (idx / (hs * T)) % nh;
        int B_idx = idx / (hs * T * nh);

        // Initialize the sum for the softmax denominator (sum of exp(scores))
        float softmax_denom_sum = 0.0f;

        // Initialize the output value for the current (B, nh, T, hs) element
        float output_value = 0.0f;

        // Iterate over the attention dimension (attention_length = T)
        // This loop computes the dot product for the current (q @ k^T) for all timesteps.
        for (int t = 0; t < T; ++t) {
            // Calculate the attention score for the current (q, k) pair.
            // This is the dot product of the query vector (q) and the key vector (k).
            // q: (B, nh, T, hs) -> q_ptr[B_idx * (nh*T*hs) + nh_idx * (T*hs) + T_idx * hs + hs_idx]
            // k: (B, nh, T, hs) -> k_ptr[B_idx * (nh*T*hs) + nh_idx * (T*hs) + t * hs + hs_idx]
            float attention_score = 0.0f;
            for (int h = 0; h < hs; ++h) {
                attention_score += q_ptr[B_idx * (nh * T * hs) + nh_idx * (T * hs) + T_idx * hs + h] *
                                   k_ptr[B_idx * (nh * T * hs) + nh_idx * (T * hs) + t * hs + h];
            }

            // Apply scaling by the square root of the head dimension (hs)
            attention_score /= sqrtf(static_cast<float>(hs));

            // Apply the causal mask.
            // The bias tensor is (1, 1, T, T) and is broadcast.
            // bias_ptr[t * T + T_idx] accesses bias[0][0][t][T_idx]
            // For causal attention, bias[0][0][t][T_idx] is 0 if t < T_idx, and 1 if t >= T_idx.
            // We need to mask out (set to -inf) if t < T_idx.
            if (bias_ptr[t * T + T_idx] == 0) {
                attention_score = -FLT_MAX; // Equivalent to float('-inf')
            }

            // Update the sum for the softmax denominator
            softmax_denom_sum += expf(attention_score);
        }

        // Store the computed sum for the softmax denominator
        // This is for potential external use or verification, as PyTorch's F.softmax handles this internally.
        // softmax_denom_ptr[B_idx * (nh * T) + nh_idx * T + T_idx] accesses softmax_denom[0][0][T_idx][t]
        softmax_denom_ptr[B_idx * (nh * T) + nh_idx * T + T_idx] = softmax_denom_sum;

        // Perform the weighted sum to produce the output for the current (B, nh, T, hs) element.
        // This is the core of the attention mechanism: a weighted sum of value vectors.
        for (int t = 0; t < T; ++t) {
            // Re-calculate the attention score (as done in the first loop)
            // This is necessary because we need the exact score for the current 't' to compute the weight.
            float attention_score = 0.0f;
            for (int h = 0; h < hs; ++h) {
                attention_score += q_ptr[B_idx * (nh * T * hs) + nh_idx * (T * hs) + T_idx * hs + h] *
                                   k_ptr[B_idx * (nh * T * hs) + nh_idx * (T * hs) + t * hs + h];
            }
            attention_score /= sqrtf(static_cast<float>(hs));

            // Apply the causal mask (as done in the first loop)
            if (bias_ptr[t * T + T_idx] == 0) {
                attention_score = -FLT_MAX; // Equivalent to float('-inf')
            }

            // Calculate the softmax weight for the current attention score
            float softmax_weight = expf(attention_score) / softmax_denom_sum;

            // Update the output value by accumulating the weighted value vector elements
            // v: (B, nh, T, hs) -> v_ptr[B_idx * (nh*T*hs) + nh_idx * (T*hs) + t * hs + hs_idx]
            output_value += softmax_weight * v_ptr[B_idx * (nh * T * hs) + nh_idx * (T * hs) + t * hs + hs_idx];
        }

        // Store the final computed output value
        // out_ptr[B_idx * (nh * T * hs) + nh_idx * (T * hs) + T_idx * hs + hs_idx]
        out_ptr[B_idx * (nh * T * hs) + nh_idx * (T * hs) + T_idx * hs + hs_idx] = output_value;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor masked_self_attention_hip(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bias) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    q = q.contiguous();
    k = k.contiguous();
    v = v.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    // These dimensions are assumed to be (B, nh, T, hs)
    int B = q.size(0);
    int nh = q.size(1);
    int T = q.size(2);
    int hs = q.size(3);

    // Create the output tensor 'y' with the same shape and options (dtype, device) as 'q'
    auto y = torch::zeros_like(q);

    // Create a tensor to store the softmax denominator sums (for potential external use)
    // This tensor has shape (B, nh, T) and is on the same device as 'q'
    auto softmax_denom = torch::zeros({B, nh, T}, q.options());

    // Get raw pointers to the tensor data
    const float* q_ptr = q.data_ptr<float>();
    const float* k_ptr = k.data_ptr<float>();
    const float* v_ptr = v.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* out_ptr = y.data_ptr<float>();
    float* softmax_denom_ptr = softmax_denom.data_ptr<float>();

    // Calculate the total number of elements in the output tensor
    int total_output_elements = B * nh * T * hs;

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    masked_self_attention_kernel<<<num_blocks, block_size>>>(
        q_ptr, k_ptr, v_ptr, out_ptr, bias_ptr, softmax_denom_ptr,
        B, nh, T, hs);

    // Return the output tensor 'y'
    return y;
}
"""

# Load the HIP kernel and its PyTorch wrapper function
masked_self_attention = load_inline(
    name="masked_self_attention",
    cpp_sources=masked_self_attention_cpp_source,
    functions=["masked_self_attention_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized multi-head masked self-attention layer with a projection at the end.
    This version uses a custom HIP kernel for the core attention mechanism.
    """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        # output projection
        self.c_proj = nn.Linear(n_embd, n_embd)
        # regularization
        self.attn_dropout = nn.Dropout(attn_pdrop)
        self.resid_dropout = nn.Dropout(resid_pdrop)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        # The original model uses a tril mask of shape (1, 1, max_seqlen, max_seqlen)
        # We will pass this mask to the custom kernel.
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd
        # Store the loaded HIP function for use in forward pass
        self.masked_self_attention_hip = masked_self_attention.masked_self_attention_hip

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # The output of c_attn is (B, T, 3 * n_embd), which we split into q, k, v
        q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
        
        # Reshape and transpose to (B, nh, T, hs)
        # k: (B, T, n_head, C // n_head)
        # q: (B, T, n_head, C // n_head)
        # v: (B, T, n_head, C // n_head)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # Call the custom HIP kernel for masked self-attention
        # The kernel expects (B, nh, T, hs) tensors for q, k, v
        # and a (1, 1, T, T) causal mask tensor.
        # The output 'y' will have shape (B, nh, T, hs)
        y = self.masked_self_attention_hip(q, k, v, self.bias[:, :, :T, :T])

        # The original PyTorch code performs:
        # y = y.transpose(1, 2).contiguous().view(B, T, C)
        # This reshapes (B, nh, T, hs) to (B, T, C)
        # We need to ensure our kernel output is in the correct (B, nh, T, hs) format before this reshape.
        # Since our kernel directly produces (B, nh, T, hs), we can proceed with the original PyTorch reshape.
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y

batch_size = 128
max_seqlen = 1024
seq_len = 512
n_embd = 768
n_head = 8
attn_pdrop = 0.0
resid_pdrop = 0.0

def get_inputs():
    return [torch.rand(batch_size, seq_len, n_embd)]

def get_init_inputs():
    return [n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen]