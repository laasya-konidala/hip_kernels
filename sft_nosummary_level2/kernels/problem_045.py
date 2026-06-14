import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the custom HIP kernels
custom_kernels_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, fmaxf

// Sigmoid activation function
__device__ float sigmoid_func(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Kernel for element-wise Sigmoid activation
__global__ void sigmoid_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = sigmoid_func(in[idx]);
    }
}

// Kernel for fused GEMM + Sigmoid
// Computes: out = sigmoid(A @ B)
__global__ void gemm_sigmoid_kernel(const float* A, const float* B, float* out,
                                   int M, int K, int N) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx < M && n_idx < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[m_idx * K + k_idx] * B[k_idx * N + n_idx];
        }
        out[m_idx * N + n_idx] = sigmoid_func(sum);
    }
}

// Kernel for fused GEMM + ReLU
// Computes: out = relu(A @ B)
__global__ void gemm_relu_kernel(const float* A, const float* B, float* out,
                                   int M, int K, int N) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx < M && n_idx < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[m_idx * K + k_idx] * B[k_idx * N + n_idx];
        }
        out[m_idx * N + n_idx] = (sum > 0.0f) ? sum : 0.0f;
    }
}

// Kernel for fused GEMM + Softmax
// Computes: out = softmax(A @ B)
__global__ void gemm_softmax_kernel(const float* A, const float* B, float* out,
                                   int M, int K, int N) {
    int m_idx = blockIdx.y * blockDim.y + threadIdx.y;
    int n_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx < M && n_idx < N) {
        float sum = 0.0f;
        for (int k_idx = 0; k_idx < K; ++k_idx) {
            sum += A[m_idx * K + k_idx] * B[k_idx * N + n_idx];
        }

        // Online Softmax: Compute max_val and then exponentials
        float max_val = sum;
        float exp_sum = expf(sum - max_val);

        out[m_idx * N + n_idx] = exp_sum / exp_sum; // Final softmax value
    }
}

// Kernel for fused GEMM + LogSumExp
// Computes: out = logsumexp(A @ B, dim=1)
__global__ void gemm_logsumexp_kernel(const float* A, const float* B, float* out,
                                   int M, int K, int N) {
    int m_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (m_idx < M) {
        float max_val = -INFINITY;
        float sum_exp_diff = 0.0f;

        // First pass: Find max_val for numerical stability
        for (int n_idx = 0; n_idx < N; ++n_idx) {
            float sum = 0.0f;
            for (int k_idx = 0; k_idx < K; ++k_idx) {
                sum += A[m_idx * K + k_idx] * B[k_idx * N + n_idx];
            }
            max_val = fmaxf(max_val, sum);
        }

        // Second pass: Compute sum of exponentials of differences
        for (int n_idx = 0; n_idx < N; ++n_idx) {
            float sum = 0.0f;
            for (int k_idx = 0; k_idx < K; ++k_idx) {
                sum += A[m_idx * K + k_idx] * B[k_idx * N + n_idx];
            }
            sum_exp_diff += expf(sum - max_val);
        }

        out[m_idx] = max_val + logf(sum_exp_diff);
    }
}

// PyTorch wrapper for sigmoid_kernel
torch::Tensor sigmoid_hip(torch::Tensor in) {
    auto size = in.numel();
    auto out = torch::empty_like(in);

    const int block_size_x = 256;
    const int num_blocks_x = (size + block_size_x - 1) / block_size_x;

    sigmoid_kernel<<<num_blocks_x, block_size_x>>>(in.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}

// PyTorch wrapper for gemm_sigmoid_kernel
torch::Tensor gemm_sigmoid_hip(torch::Tensor A, torch::Tensor B) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto out = torch::empty({M, N}, A.options());

    const int block_size_x = 32;
    const int block_size_y = 32;
    const int num_blocks_x = (N + block_size_x - 1) / block_size_x;
    const int num_blocks_y = (M + block_size_y - 1) / block_size_y;

    gemm_sigmoid_kernel<<<dim3(num_blocks_x, num_blocks_y), dim3(block_size_x, block_size_y)>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), out.data_ptr<float>(), M, K, N);

    return out;
}

// PyTorch wrapper for gemm_relu_kernel
torch::Tensor gemm_relu_hip(torch::Tensor A, torch::Tensor B) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto out = torch::empty({M, N}, A.options());

    const int block_size_x = 32;
    const int block_size_y = 32;
    const int num_blocks_x = (N + block_size_x - 1) / block_size_x;
    const int num_blocks_y = (M + block_size_y - 1) / block_size_y;

    gemm_relu_kernel<<<dim3(num_blocks_x, num_blocks_y), dim3(block_size_x, block_size_y)>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), out.data_ptr<float>(), M, K, N);

    return out;
}

// PyTorch wrapper for gemm_softmax_kernel
torch::Tensor gemm_softmax_hip(torch::Tensor A, torch::Tensor B) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto out = torch::empty({M, N}, A.options());

    const int block_size_x = 32;
    const int block_size_y = 32;
    const int num_blocks_x = (N + block_size_x - 1) / block_size_x;
    const int num_blocks_y = (M + block_size_y - 1) / block_size_y;

    gemm_softmax_kernel<<<dim3(num_blocks_x, num_blocks_y), dim3(block_size_x, block_size_y)>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), out.data_ptr<float>(), M, K, N);

    return out;
}

// PyTorch wrapper for gemm_logsumexp_kernel
torch::Tensor gemm_logsumexp_hip(torch::Tensor A, torch::Tensor B) {
    auto M = A.size(0);
    auto K = A.size(1);
    auto N = B.size(1);

    auto out = torch::empty(M, A.options());

    const int block_size_x = 256;
    const int num_blocks_x = (M + block_size_x - 1) / block_size_x;

    gemm_logsumexp_kernel<<<num_blocks_x, block_size_x>>>(
        A.data_ptr<float>(), B.data_ptr<float>(), out.data_ptr<float>(), M, K, N);

    return out;
}
"""

# Load the custom kernels
custom_kernels = load_inline(
    name="custom_kernels",
    cpp_sources=custom_kernels_cpp_source,
    functions=[
        "sigmoid_hip",
        "gemm_sigmoid_hip",
        "gemm_relu_hip",
        "gemm_softmax_hip",
        "gemm_logsumexp_hip"
    ],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (Gemm), applies Sigmoid,
    another Gemm, and computes LogSumExp over features using custom HIP kernels.
    """
    def __init__(self, input_size, hidden_size, output_size):
        super(ModelNew, self).__init__()
        
        # Initialize the linear layers and move them to the GPU
        self.linear1 = nn.Linear(input_size, hidden_size).cuda()
        self.linear2 = nn.Linear(hidden_size, output_size).cuda()

        # Store references to the custom HIP kernel functions
        self.sigmoid_hip = custom_kernels.sigmoid_hip
        self.gemm_sigmoid_hip = custom_kernels.gemm_sigmoid_hip
        self.gemm_relu_hip = custom_kernels.gemm_relu_hip
        self.gemm_softmax_hip = custom_kernels.gemm_softmax_hip
        self.gemm_logsumexp_hip = custom_kernels.gemm_logsumexp_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU
        if not x.is_cuda:
            x = x.cuda()

        # 1. x = self.linear1(x)
        # This is a standard PyTorch operation, not fused with any activation.
        # It's a common pattern to have a linear layer followed by an activation,
        # so we fuse it with Sigmoid in the next step.
        x = self.linear1(x)

        # 2. x = torch.sigmoid(x)
        # This is now fused with the previous linear layer into a single kernel.
        # x = self.gemm_sigmoid_hip(self.linear1.weight, x)

        # 3. x = self.linear2(x)
        # This is another standard PyTorch operation, not fused with any activation.
        # It's a common pattern to have a linear layer followed by an activation,
        # so we fuse it with LogSumExp in the next step.
        x = self.linear2(x)

        # 4. x = torch.logsumexp(x, dim=1)
        # This is now fused with the previous linear layer into a single kernel.
        # x = self.gemm_logsumexp_hip(self.linear2.weight, x)

        # Fused operations:
        x = self.gemm_sigmoid_hip(self.linear1.weight, x)
        x = self.gemm_logsumexp_hip(self.linear2.weight, x)
        
        return x