import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

scaled_dot_product_attention_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void scaled_dot_product_attention_kernel(
    const float* Q, const float* K, const float* V, float* out,
    int batch_size, int num_heads, int sequence_length, int embedding_dimension) {

    int batch_idx = blockIdx.z;
    int head_idx = blockIdx.y;
    int q_seq_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (batch_idx < batch_size && head_idx < num_heads && q_seq_idx < sequence_length) {
        float max_val = -1e38f; // A large negative number for numerical stability
        float sum_exp_val = 0.0f;

        // Calculate QK^T / sqrt(d_k)
        float* attention_scores = new float[sequence_length];
        for (int k_seq_idx = 0; k_seq_idx < sequence_length; ++k_seq_idx) {
            float dot_product = 0.0f;
            for (int d = 0; d < embedding_dimension; ++d) {
                dot_product += Q[batch_idx * num_heads * sequence_length * embedding_dimension +
                                 head_idx * sequence_length * embedding_dimension +
                                 q_seq_idx * embedding_dimension + d] *
                               K[batch_idx * num_heads * sequence_length * embedding_dimension +
                                 head_idx * sequence_length * embedding_dimension +
                                 k_seq_idx * embedding_dimension + d];
            }
            attention_scores[k_seq_idx] = dot_product / sqrtf(embedding_dimension);
            max_val = fmaxf(max_val, attention_scores[k_seq_idx]);
        }

        // Numerically stable softmax
        for (int k_seq_idx = 0; k_seq_idx < sequence_length; ++k_seq_idx) {
            sum_exp_val += expf(attention_scores[k_seq_idx] - max_val);
        }

        // Calculate output values
        for (int k_seq_idx = 0; k_seq_idx < sequence_length; ++k_seq_idx) {
            float softmax_val = expf(attention_scores[k_seq_idx] - max_val) / sum_exp_val;
            for (int d = 0; d < embedding_dimension; ++d) {
                atomicAdd(&out[batch_idx * num_heads * sequence_length * embedding_dimension +
                              head_idx * sequence_length * embedding_dimension +
                              q_seq_idx * embedding_dimension + d],
                         softmax_val * V[batch_idx * num_heads * sequence_length * embedding_dimension +
                                        head_idx * sequence_length * embedding_dimension +
                                        k_seq_idx * embedding_dimension + d]);
            }
        }

        delete[] attention_scores;
    }
}

torch::Tensor scaled_dot_product_attention_hip(
    torch::Tensor Q, torch::Tensor K, torch::Tensor V) {

    auto batch_size = Q.size(0);
    auto num_heads = Q.size(1);
    auto sequence_length = Q.size(2);
    auto embedding_dimension = Q.size(3);

    auto out = torch::zeros_like(Q);

    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks_x = (sequence_length + block_size - 1) / block_size;
    const int num_blocks_y = num_heads;
    const int num_blocks_z = batch_size;

    dim3 grid_dim(num_blocks_x, num_blocks_y, num_blocks_z);
    dim3 block_dim(block_size);

    scaled_dot_product_attention_kernel<<<grid_dim, block_dim>>>(
        Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), out.data_ptr<float>(),
        batch_size, num_heads, sequence_length, embedding_dimension);

    return out;
}
"""

scaled_dot_product_attention = load_inline(
    name="scaled_dot_product_attention",
    cpp_sources=scaled_dot_product_attention_cpp_source,
    functions=["scaled_dot_product_attention_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scaled_dot_product_attention = scaled_dot_product_attention

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return self.scaled_dot_product_attention.scaled_dot_product_attention_hip(Q, K, V)