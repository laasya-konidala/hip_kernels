import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

layer_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void layer_norm_kernel(const float* x, float* out, const float* gamma, const float* beta, float eps, int N, int M) {
    int n_idx = blockIdx.x;

    if (n_idx < N) {
        float sum_sq = 0.0f;
        float sum_val = 0.0f;

        // Compute sum and sum_sq for the current slice
        for (int m_idx = 0; m_idx < M; ++m_idx) {
            float val = x[n_idx * M + m_idx];
            sum_val += val;
            sum_sq += val * val;
        }

        float mean = sum_val / M;
        float variance = sum_sq / M - mean * mean;
        float stddev_inv = rsqrtf(variance + eps);

        // Apply normalization and affine transformation
        for (int m_idx = 0; m_idx < M; ++m_idx) {
            float val = x[n_idx * M + m_idx];
            out[n_idx * M + m_idx] = gamma[m_idx] * (val - mean) * stddev_inv + beta[m_idx];
        }
    }
}

torch::Tensor layer_norm_hip(torch::Tensor x, torch::Tensor gamma, torch::Tensor beta, float eps) {
    auto N = x.size(0);
    auto M = x.numel() / N;

    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = N;

    layer_norm_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        N,
        M
    );

    return out;
}
"""

layer_norm = load_inline(
    name="layer_norm",
    cpp_sources=layer_norm_cpp_source,
    functions=["layer_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, normalized_shape: tuple):
        super(ModelNew, self).__init__()
        self.normalized_shape = normalized_shape
        self.eps = 1e-5 # Default epsilon for nn.LayerNorm

        # Initialize gamma and beta parameters
        self.gamma = nn.Parameter(torch.ones(normalized_shape))
        self.beta = nn.Parameter(torch.zeros(normalized_shape))

        self.layer_norm_op = layer_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure input tensor is on the correct device and is contiguous
        if not x.is_cuda:
            x = x.cuda()
        if not x.is_contiguous():
            x = x.contiguous()

        # Flatten the input tensor to 2D (N, M) where N is the batch dimension and M is the flattened feature dimension
        N = x.size(0)
        M = x.numel() // N
        x_flat = x.view(N, M)

        # Flatten gamma and beta to match the feature dimension M
        gamma_flat = self.gamma.view(-1)
        beta_flat = self.beta.view(-1)

        # Call the custom HIP kernel for layer normalization
        out_flat = self.layer_norm_op.layer_norm_hip(x_flat, gamma_flat, beta_flat, self.eps)

        # Reshape the output back to the original input shape
        out = out_flat.view_as(x)
        return out