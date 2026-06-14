import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

relu_self_attention_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf, tanhf, fmaxf

__device__ float gelu_fused(float x) {
    const float k_gelu_coeff = 0.044715f;
    const float k_sqrt_2_over_pi = 0.7978845608f; // sqrt(2/pi)
    return 0.5f * x * (1.0f + tanhf(k_sqrt_2_over_pi * (x + k_gelu_coeff * x * x * x)));
}

__global__ void gelu_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = gelu_fused(in[idx]);
    }
}

__global__ void relu_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(0.0f, in[idx]);
    }
}

__global__ void causal_self_attention_kernel(
    const float* q, const float* k, const float* v, float* out,
    int B, int T, int nh, int hs, const float* bias_mask) {

    int b_idx = blockIdx.x;
    int t_idx = blockIdx.y;

    if (b_idx < B && t_idx < T) {
        float max_val = -1e9f; // Large negative number for log-sum-exp trick
        float sum_exp_val = 0.0f;

        // Compute the dot product and apply the mask
        for (int t_k = 0; t_k < T; ++t_k) {
            float val = 0.0f;
            for (int h = 0; h < hs; ++h) {
                val += q[b_idx * nh * T * hs + t_idx * nh * hs + h] *
                       k[b_idx * nh * T * hs + h * T + t_k * hs + h];
            }
            val *= 1.0f / sqrtf(hs);

            // Apply causal mask
            if (bias_mask[t_idx * T + t_k] == 0) {
                val = -1e9f; // Large negative number for masking
            }

            max_val = fmaxf(max_val, val);
        }

        // Numerically stable computation of softmax using log-sum-exp trick
        for (int t_k = 0; t_k < T; ++t_k) {
            float val = 0.0f;
            for (int h = 0; h < hs; ++h) {
                val += q[b_idx * nh * T * hs + t_idx * nh * hs + h] *
                       k[b_idx * nh * T * hs + h * T + t_k * hs + h];
            }
            val *= 1.0f / sqrtf(hs);

            // Apply causal mask
            if (bias_mask[t_idx * T + t_k] == 0) {
                val = -1e9f; // Large negative number for masking
            }

            sum_exp_val += expf(val - max_val);
        }

        for (int t_k = 0; t_k < T; ++t_k) {
            float val = 0.0f;
            for (int h = 0; h < hs; ++h) {
                val += q[b_idx * nh * T * hs + t_idx * nh * hs + h] *
                       k[b_idx * nh * T * hs + h * T + t_k * hs + h];
            }
            val *= 1.0f / sqrtf(hs);

            // Apply causal mask
            if (bias_mask[t_idx * T + t_k] == 0) {
                val = -1e9f; // Large negative number for masking
            }

            float softmax_val = expf(val - max_val) / sum_exp_val;

            // ReLU activation on the softmax output
            if (softmax_val > 0.0f) {
                for (int h = 0; h < hs; ++h) {
                    atomicAdd(&out[b_idx * nh * T * hs + t_idx * nh * hs + h],
                               softmax_val * v[b_idx * nh * T * hs + t_k * nh * hs + h]);
                }
            }
        }
    }
}

torch::Tensor gelu_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}

torch::Tensor relu_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    relu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}

torch::Tensor causal_self_attention_hip(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bias_mask) {

    int B = q.size(0);
    int T = q.size(2);
    int nh = q.size(1);
    int hs = q.size(3);

    auto out = torch::zeros({B, nh, T, hs}, q.options());

    const int block_size_x = 32; // Block size for B dimension
    const int block_size_y = 32; // Block size for T dimension
    const int num_blocks_x = B;
    const int num_blocks_y = T;

    causal_self_attention_kernel<<<dim3(num_blocks_x, num_blocks_y), dim3(block_size_x, block_size_y)>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
        B, T, nh, hs, bias_mask.data_ptr<float>());

    return out;
}
"""

gelu = load_inline(
    name="gelu",
    cpp_sources=relu_self_attention_cpp_source,
    functions=["gelu_hip"],
    verbose=True,
)

relu = load_inline(
    name="relu",
    cpp_sources=relu_self_attention_cpp_source,
    functions=["relu_hip"],
    verbose=True,
)

causal_self_attention = load_inline(
    name="causal_self_attention",
    cpp_sources=relu_self_attention_cpp_source,
    functions=["causal_self_attention_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """A multi-head masked self-attention layer with a projection at the end that uses ReLU instead of Softmax.
    It is possible to use torch.nn.MultiheadAttention here but I am including an
    explicit implementation here to show that there is nothing too scary here.
    """

    def __init__(self, n_embd, n_head, max_seqlen):
        super().__init__()
        assert n_embd % n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(n_embd, 3 * n_embd)
        # output projection
        self.c_proj = nn.Linear(n_embd, n_embd)
        # causal mask to ensure that attention is only applied to the left in the input sequence
        self.register_buffer("bias", torch.tril(torch.ones(max_seqlen, max_seqlen))
                                     .view(1, 1, max_seqlen, max_seqlen))
        self.n_head = n_head
        self.n_embd = n_embd
        self.gelu_op = gelu
        self.relu_op = relu
        self.causal_self_attention_op = causal_self_attention

    def forward(self, x):
        B, T, C = x.size() # batch size, sequence length, embedding dimensionality (n_embd)

        # Calculate query, key, values for all heads in batch and move head forward to be the batch dim
        qkv_out = self.c_attn(x)
        q, k, v = qkv_out.split(self.n_embd, dim=2)
        
        # Apply GELU activation to Q, K, V
        q = self.gelu_op.gelu_hip(q)
        k = self.gelu_op.gelu_hip(k)
        v = self.gelu_op.gelu_hip(v)

        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # (B, nh, T, hs)

        # Causal self-attention; Self-attend: (B, nh, T, hs) x (B, nh, hs, T) -> (B, nh, T, T)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
        
        # Apply ReLU activation to the attention scores
        att = self.relu_op.relu_hip(att)

        # Use custom HIP kernel for causal self-attention with ReLU activation
        y = self.causal_self_attention_op.causal_self_attention_hip(q, k, v, self.bias[:,:,:T,:T])
        
        y = y.transpose(1, 2).contiguous().view(B, T, C) # re-assemble all head outputs side by side

        return y