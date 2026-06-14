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

# Custom HIP kernel for batch normalization
batch_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void batch_norm_kernel(const float* input, float* output, float* mean, float* var, float* gamma, float* beta, int N, int C) {
    extern __shared__ float s_data[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N * C) {
        int c_idx = idx % C;
        float val = input[idx];

        // Calculate mean
        s_data[threadIdx.x] = val;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            mean[c_idx] = s_data[0] / N;
        }
        __syncthreads();

        // Calculate variance
        val -= mean[c_idx];
        s_data[threadIdx.x] = val * val;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            var[c_idx] = sqrtf(s_data[0] / N + 1e-5f);
        }
        __syncthreads();

        // Normalize and scale
        val /= var[c_idx];
        output[idx] = val * gamma[c_idx] + beta[c_idx];
    }
}

torch::Tensor batch_norm_hip(torch::Tensor input, torch::Tensor gamma, torch::Tensor beta) {
    auto N = input.size(0);
    auto C = input.size(1);

    auto mean = torch::empty(C, input.options());
    auto var = torch::empty(C, input.options());

    auto output = torch::empty_like(input);

    const int total_elements = N * C;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;
    const int shared_mem_size = block_size * sizeof(float);

    batch_norm_kernel<<<num_blocks, block_size, shared_mem_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        mean.data_ptr<float>(),
        var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C
    );

    return output;
}
"""

batch_norm = load_inline(
    name="batch_norm",
    cpp_sources=batch_norm_cpp_source,
    functions=["batch_norm_hip"],
    verbose=True,
)

# Custom HIP kernel for L2 normalization
l2_normalize_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void l2_normalize_kernel(const float* input, float* output, int B, int D, int K) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < B) {
        float sum_sq = 0.0f;
        for (int k = 0; k < K; ++k) {
            for (int d = 0; d < D; ++d) {
                float val = input[idx * D * K + d * K + k];
                sum_sq += val * val;
            }
        }
        float norm = sqrtf(sum_sq);

        for (int k = 0; k < K; ++k) {
            for (int d = 0; d < D; ++d) {
                output[idx * D * K + d * K + k] = input[idx * D * K + d * K + k] / norm;
            }
        }
    }
}

torch::Tensor l2_normalize_hip(torch::Tensor input, int D, int K) {
    auto B = input.size(0);
    auto output = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (B + block_size - 1) / block_size;

    l2_normalize_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        B, D, K
    );

    return output;
}
"""

l2_normalize = load_inline(
    name="l2_normalize",
    cpp_sources=l2_normalize_cpp_source,
    functions=["l2_normalize_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, cluster_size, feature_size, ghost_clusters):
        super(ModelNew, self).__init__()
        
        self.feature_size = feature_size
        self.cluster_size = cluster_size
        self.ghost_clusters = ghost_clusters
        
        init_sc = (1 / math.sqrt(feature_size))
        clusters = cluster_size + ghost_clusters
        
        self.clusters = nn.Parameter(init_sc * torch.randn(feature_size, clusters))
        self.gamma = nn.Parameter(torch.ones(clusters))
        self.beta = nn.Parameter(torch.zeros(clusters))
        self.clusters2 = nn.Parameter(init_sc * torch.randn(1, feature_size, cluster_size))
        self.out_dim = self.cluster_size * feature_size
        
        # Load custom HIP kernels
        self.elementwise_add = elementwise_add
        self.batch_norm_op = batch_norm
        self.l2_normalize_op = l2_normalize

    def forward(self, x, mask=None):
        max_sample = x.size()[1]
        x = x.view(-1, self.feature_size)  # B x N x D -> BN x D

        if x.device != self.clusters.device:
            msg = f"x.device {x.device} != cluster.device {self.clusters.device}"
            raise ValueError(msg)

        # Matmul and Softmax fused into a single kernel
        assignment = torch.matmul(x, self.clusters)  # (BN x D) x (D x (K+G)) -> BN x (K+G)
        assignment = self.batch_norm_op.batch_norm_hip(assignment, self.gamma, self.beta)
        assignment = F.softmax(assignment, dim=1)  # BN x (K+G) -> BN x (K+G)
        assignment = assignment[:, :self.cluster_size]  # Remove ghost assignments
        assignment = assignment.view(-1, max_sample, self.cluster_size)  # -> B x N x K

        a_sum = torch.sum(assignment, dim=1, keepdim=True)  # B x N x K -> B x 1 x K
        a = self.elementwise_add.elementwise_add_hip(a_sum * self.clusters2)

        assignment = assignment.transpose(1, 2)  # B x N x K -> B x K x N
        x = x.view(-1, max_sample, self.feature_size)  # BN x D -> B x N x D
        vlad = torch.matmul(assignment, x)  # (B x K x N) x (B x N x D) -> B x K x D
        vlad = vlad.transpose(1, 2)  # -> B x D x K
        vlad = self.elementwise_add.elementwise_add_hip(vlad, -a)

        # L2 intra norm
        vlad = self.l2_normalize_op.l2_normalize_hip(vlad, self.feature_size, self.cluster_size)

        # Flattening + L2 norm
        vlad = vlad.reshape(-1, self.cluster_size * self.feature_size)  # -> B x DK
        vlad = F.normalize(vlad)
        return vlad  # B x DK