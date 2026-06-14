import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for element-wise addition
elementwise_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

elementwise_add = load_inline(
    name="elementwise_add",
    cpp_sources=elementwise_add_cpp_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

# Custom HIP kernel for GELU activation
gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, sqrtf

__global__ void gelu_kernel(const float* x, float* out, int size) {
    const float k_gelu_const = 0.044715f;
    const float k_sqrt_2_over_pi = 0.7978845608f; // sqrt(2/pi)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        out[idx] = 0.5f * val * (1.0f + tanhf(k_sqrt_2_over_pi * (val + k_gelu_const * val * val * val)));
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
"""

gelu = load_inline(
    name="gelu",
    cpp_sources=gelu_cpp_source,
    functions=["gelu_hip"],
    verbose=True,
)

# Custom HIP kernel for causal self-attention
causal_self_attention_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void causal_self_attention_kernel(
    const float* q, const float* k, const float* v, float* out,
    int B, int T, int nh, int hs, const float* bias) {

    int b_idx = blockIdx.x;
    int t_idx = blockIdx.y;

    if (b_idx < B && t_idx < T) {
        float max_val = -FLT_MAX;
        float sum_weighted_v[hs];

        #pragma unroll
        for (int i = 0; i < hs; ++i) {
            sum_weighted_v[i] = 0.0f;
        }

        for (int t_k = 0; t_k <= t_idx; ++t_k) {
            float dot_product = 0.0f;
            #pragma unroll
            for (int i = 0; i < hs; ++i) {
                dot_product += q[b_idx * nh * T * hs + t_idx * hs + i] *
                               k[b_idx * nh * T * hs + t_k * hs + i];
            }
            dot_product *= 1.0f / sqrtf(hs);

            if (bias[b_idx * 1 * T * T + 0 * T + t_idx * T + t_k] == 0) {
                dot_product = -FLT_MAX;
            }

            float weight = expf(dot_product);
            max_val = fmaxf(max_val, dot_product);

            #pragma unroll
            for (int i = 0; i < hs; ++i) {
                sum_weighted_v[i] += weight * v[b_idx * nh * T * hs + t_k * hs + i];
            }
        }

        float sum_weights = 0.0f;
        for (int t_k = 0; t_k <= t_idx; ++t_k) {
            float dot_product = 0.0f;
            #pragma unroll
            for (int i = 0; i < hs; ++i) {
                dot_product += q[b_idx * nh * T * hs + t_idx * hs + i] *
                               k[b_idx * nh * T * hs + t_k * hs + i];
            }
            dot_product *= 1.0f / sqrtf(hs);

            if (bias[b_idx * 1 * T * T + 0 * T + t_idx * T + t_k] == 0) {
                dot_product = -FLT_MAX;
            }

            sum_weights += expf(dot_product - max_val);
        }

        #pragma unroll
        for (int i = 0; i < hs; ++i) {
            out[b_idx * nh * T * hs + t_idx * hs + i] = sum_weighted_v[i] / sum_weights;
        }
    }
}

torch::Tensor causal_self_attention_hip(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor bias) {

    auto B = q.size(0);
    auto T = q.size(2);
    auto nh = q.size(1);
    auto hs = q.size(3);

    auto out = torch::empty_like(q);

    const int block_size_x = 32;
    const int block_size_y = 32;
    const int grid_dim_x = B;
    const int grid_dim_y = T;

    causal_self_attention_kernel<<<dim3(grid_dim_x, grid_dim_y), dim3(block_size_x, block_size_y)>>>(
        q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(),
        B, T, nh, hs, bias.data_ptr<float>()
    );

    return out;
}
"""

causal_self_attention = load_inline(
    name="causal_self_attention",
    cpp_sources=causal_self_attention_cpp_source,
    functions=["causal_self_attention_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """ an unassuming Transformer block """

    def __init__(self, n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen):
        super().__init__()
        self.ln_1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, attn_pdrop, resid_pdrop, max_seqlen)
        self.ln_2 = nn.LayerNorm(n_embd)
        self.mlp = nn.ModuleDict(dict(
            c_fc    = nn.Linear(n_embd, 4 * n_embd),
            c_proj  = nn.Linear(4 * n_embd, n_embd),
            act     = NewGELU(), # Using the original NewGELU for now, will replace later
            dropout = nn.Dropout(resid_pdrop),
        ))
        m = self.mlp
        self.mlpf = lambda x: m.dropout(m.c_proj(m.act(m.c_fc(x)))) # MLP forward

        # Custom HIP kernel handles
        self.elementwise_add = elementwise_add
        self.gelu = gelu
        self.causal_self_attention = causal_self_attention

    def forward(self, x):
        # Optimized residual connection using custom HIP kernel
        x = self.elementwise_add.elementwise_add_hip(x, self.attn(self.ln_1(x)))
        
        # Optimized MLP forward pass
        x_ln2 = self.ln_2(x)
        x_mlpf_c_fc = self.mlp.c_fc(x_ln2)
        x_mlpf_act = self.gelu.gelu_hip(x_mlpf_c_fc)
        x_mlpf_c_proj = self.mlp.c_proj(x_mlpf_act)
        x_mlpf_dropout = self.mlp.dropout(x_mlpf_c_proj)
        
        # Optimized residual connection using custom HIP kernel
        x = self.elementwise_add.elementwise_add_hip(x, x_mlpf_dropout)
        
        return x