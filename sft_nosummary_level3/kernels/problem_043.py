import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source for fused QKV projection and split
fused_qkv_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void fused_qkv_kernel(const float* x, float* q_out, float* k_out, float* v_out,
                                 int B, int T, int C, int C_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * T * C;

    if (idx < total_elements) {
        int b = idx / (T * C);
        int t = (idx / C) % T;
        int c = idx % C;

        float val = x[b * T * C + t * C + c];

        // Calculate output indices
        int q_idx = b * T * C_out + t * C_out + c;
        int k_idx = b * T * C_out + t * C_out + c;
        int v_idx = b * T * C_out + t * C_out + c;

        q_out[q_idx] = val;
        k_out[k_idx] = val;
        v_out[v_idx] = val;
    }
}

torch::Tensor fused_qkv_hip(torch::Tensor x, int C_out) {
    auto B = x.size(0);
    auto T = x.size(1);
    auto C = x.size(2);

    auto q_out = torch::empty({B, T, C_out}, x.options());
    auto k_out = torch::empty({B, T, C_out}, x.options());
    auto v_out = torch::empty({B, T, C_out}, x.options());

    const int block_size = 256;
    const int num_blocks = (B * T * C + block_size - 1) / block_size;

    fused_qkv_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        q_out.data_ptr<float>(),
        k_out.data_ptr<float>(),
        v_out.data_ptr<float>(),
        B, T, C, C_out
    );

    return std::make_tuple(q_out, k_out, v_out);
}
"""

fused_qkv = load_inline(
    name="fused_qkv",
    cpp_sources=fused_qkv_cpp_source,
    functions=["fused_qkv_hip"],
    verbose=True,
)

# Define the HIP kernel source for fused attention and dropout
fused_attention_dropout_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>
#include <limits>

__global__ void fused_attention_dropout_kernel(const float* q, const float* k, const float* v, float* out,
                                                const float* bias, float* softmax_out, float dropout_prob,
                                                int B, int nh, int T, int hs) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * T * T;

    if (idx < total_elements) {
        int b = idx / (T * T);
        int t = (idx / T) % T;
        int tt = idx % T;

        float sum = 0.0f;
        float max_val = -std::numeric_limits<float>::infinity();

        // Compute max for numerical stability
        for (int h = 0; h < nh; ++h) {
            float val = q[b * T * hs + t * hs + h] * k[b * nh * T * hs + h * T * hs + tt * hs];
            max_val = fmaxf(max_val, val);
        }

        // Compute sum of exponentials
        for (int h = 0; h < nh; ++h) {
            float val = q[b * T * hs + t * hs + h] * k[b * nh * T * hs + h * T * hs + tt * hs];
            sum += expf(val - max_val);
        }

        float softmax_val = expf((q[b * T * hs + t * hs] * k[b * nh * T * hs + tt * hs]) - max_val) / sum;
        softmax_out[idx] = softmax_val;

        // Apply causal mask
        if (bias[b * 1 * T * T + 0 * T * T + t * T + tt] == 0) {
            softmax_val = 0.0f;
        }

        // Apply dropout
        if (dropout_prob > 0.0f && static_cast<float>(rand()) / RAND_MAX < dropout_prob) {
            softmax_val = 0.0f;
        }

        // Compute final output
        float final_sum = 0.0f;
        for (int h = 0; h < nh; ++h) {
            final_sum += softmax_val * v[b * nh * T * hs + h * T * hs + tt * hs];
        }
        out[b * T * hs + t * hs] = final_sum;
    }
}

torch::Tensor fused_attention_dropout_hip(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bias, float dropout_prob) {
    auto B = q.size(0);
    auto nh = q.size(1);
    auto T = q.size(2);
    auto hs = q.size(3);

    auto out = torch::empty({B, T, hs}, q.options());
    auto softmax_out = torch::empty({B, T, T}, q.options());

    const int block_size = 256;
    const int num_blocks = (B * T * T + block_size - 1) / block_size;

    fused_attention_dropout_kernel<<<num_blocks, block_size>>>(
        q.data_ptr<float>(),
        k.data_ptr<float>(),
        v.data_ptr<float>(),
        out.data_ptr<float>(),
        bias.data_ptr<float>(),
        softmax_out.data_ptr<float>(),
        dropout_prob,
        B, nh, T, hs
    );

    return out;
}
"""

fused_attention_dropout = load_inline(
    name="fused_attention_dropout",
    cpp_sources=fused_attention_dropout_cpp_source,
    functions=["fused_attention_dropout_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """A vanilla multi-head masked self-attention layer with a projection at the end.
    It is possible to use torch.nn.MultiheadAttention here but I am including an
    explicit implementation here to show that there is nothing too scary here.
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
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd
        self.fused_qkv = fused_qkv
        self.fused_attention_dropout = fused_attention_dropout

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # Calculate query, key, values for all heads in batch and move head forward to be the batch dim
        # Using fused kernel for QKV projection and split
        q, k, v = self.fused_qkv.fused_qkv_hip(self.c_attn(x), self.n_embd)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # Causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        # Using fused kernel for attention and dropout
        y = self.fused_attention_dropout.fused_attention_dropout_hip(q, k, v, self.bias, self.attn_dropout.p)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        # output projection
        y = self.resid_dropout(self.c_proj(y))
        return y