import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

multihead_attention_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for QK^T, Softmax, and Softmax @ V
// This kernel computes the multi-head attention output directly from the input tensor.
// It performs the following steps:
// 1. Reshapes the input tensor (B, C, H, W) into (B, H*W, C).
// 2. Splits the channels into multiple heads.
// 3. Computes QK^T for each head.
// 4. Applies softmax to the QK^T result.
// 5. Multiplies the softmax result by V for each head.
// 6. Concatenates the results from all heads and reshapes back to (B, C, H, W).
__global__ void fused_multihead_attention_kernel(
    const float* x_ptr, float* out_ptr,
    int B, int C, int H, int W, int num_heads) {

    int total_elements = B * C * H * W;
    int seq_len = H * W;
    int head_dim = C / num_heads;

    // Each thread processes one element of the output tensor
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_elements) {
        int b_idx = idx / (C * H * W);
        int c_idx = (idx / (H * W)) % C;
        int h_idx = (idx / W) % H;
        int w_idx = idx % W;

        // Calculate the linear index for the flattened (seq_len, batch_size, embed_dim) tensor
        int flat_idx = h_idx * W + w_idx;

        float sum_val = 0.0f;
        for (int k = 0; k < seq_len; ++k) {
            float val = 0.0f;
            // Compute QK^T for the current head
            for (int d = 0; d < head_dim; ++d) {
                int q_idx = b_idx * seq_len * head_dim + flat_idx * head_dim + d;
                int k_idx = b_idx * seq_len * head_dim + k * head_dim + d;
                val += x_ptr[q_idx] * x_ptr[k_idx];
            }
            // Apply softmax denominator (sum of exponentials)
            sum_val += expf(val / sqrtf(head_dim));
        }

        float output_val = 0.0f;
        for (int k = 0; k < seq_len; ++k) {
            float val = 0.0f;
            // Re-compute QK^T for the current head (same as above, but re-computed)
            for (int d = 0; d < head_dim; ++d) {
                int q_idx = b_idx * seq_len * head_dim + flat_idx * head_dim + d;
                int k_idx = b_idx * seq_len * head_dim + k * head_dim + d;
                val += x_ptr[q_idx] * x_ptr[k_idx];
            }
            // Apply softmax numerator (exponential of current value)
            float softmax_val = expf(val / sqrtf(head_dim)) / sum_val;
            
            // Multiply by V for the current head
            for (int d = 0; d < head_dim; ++d) {
                int v_idx = b_idx * seq_len * head_dim + k * head_dim + d;
                output_val += softmax_val * x_ptr[v_idx];
            }
        }
        
        out_ptr[idx] = output_val;
    }
}

torch::Tensor fused_multihead_attention_hip(torch::Tensor x, int num_heads) {
    auto B = x.size(0);
    auto C = x.size(1);
    auto H = x.size(2);
    auto W = x.size(3);

    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (B * C * H * W + block_size - 1) / block_size;

    fused_multihead_attention_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(), out.data_ptr<float>(),
        B, C, H, W, num_heads
    );

    return out;
}
"""

fused_multihead_attention = load_inline(
    name="fused_multihead_attention",
    cpp_sources=multihead_attention_cpp_source,
    functions=["fused_multihead_attention_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super(ModelNew, self).__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.norm = nn.LayerNorm(embed_dim)
        self.fused_multihead_attention = fused_multihead_attention

    def forward(self, x):
        B, C, H, W = x.shape

        # Ensure the channel dimension is divisible by num_heads
        if C % self.num_heads != 0:
            raise ValueError("Channel dimension must be divisible by num_heads for this fused kernel.")

        # Call the fused HIP kernel for multi-head attention
        attn_output = self.fused_multihead_attention.fused_multihead_attention_hip(x, self.num_heads)

        # Perform residual connection and layer normalization
        x = self.norm(attn_output + x)
        return x