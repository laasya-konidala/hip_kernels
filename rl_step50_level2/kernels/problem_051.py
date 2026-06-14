import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for element-wise subtraction
elementwise_subtract_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_subtract_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] - b[idx];
    }
}

torch::Tensor elementwise_subtract_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_subtract_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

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

# Custom HIP kernel for Global Average Pooling (mean along dimension 1, keepdim=True)
global_avg_pool_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void global_avg_pool_kernel(const float* x, float* out, int N, int M) {
    int n_idx = blockIdx.x;
    if (n_idx < N) {
        float sum = 0.0f;
        for (int m_idx = 0; m_idx < M; ++m_idx) {
            sum += x[n_idx * M + m_idx];
        }
        out[n_idx] = sum / M;
    }
}

torch::Tensor global_avg_pool_hip(torch::Tensor x) {
    // x is N x M
    auto N = x.size(0);
    auto M = x.size(1);
    auto out = torch::zeros({N, 1}, x.options());

    const int block_size = 256;
    const int num_blocks = N;

    global_avg_pool_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, M);

    return out;
}
"""

# Custom HIP kernel for LogSumExp (log(sum(exp(x))), along dimension 1, keepdim=True)
logsumexp_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, fmaxf

__global__ void logsumexp_kernel(const float* x, float* out, int N, int M) {
    int n_idx = blockIdx.x;
    if (n_idx < N) {
        // Find max value for numerical stability
        float max_val = -INFINITY;
        for (int m_idx = 0; m_idx < M; ++m_idx) {
            max_val = fmaxf(max_val, x[n_idx * M + m_idx]);
        }

        float sum_exp = 0.0f;
        for (int m_idx = 0; m_idx < M; ++m_idx) {
            sum_exp += expf(x[n_idx * M + m_idx] - max_val);
        }
        out[n_idx] = logf(sum_exp) + max_val;
    }
}

torch::Tensor logsumexp_hip(torch::Tensor x) {
    // x is N x M
    auto N = x.size(0);
    auto M = x.size(1);
    auto out = torch::zeros({N, 1}, x.options());

    const int block_size = 256;
    const int num_blocks = N;

    logsumexp_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), N, M);

    return out;
}
"""

# Custom HIP kernel for GELU (using approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
gelu_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, sqrtf, M_PI

__global__ void gelu_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        const float k_gelu = 0.044715f;
        const float sqrt_2_over_pi = sqrtf(2.0f / M_PI);
        float val = x[idx];
        float gelu_val = 0.5f * val * (1.0f + tanhf(sqrt_2_over_pi * (val + k_gelu * val * val * val)));
        out[idx] = gelu_val;
    }
}

torch::Tensor gelu_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    gelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the custom HIP kernels
elementwise_subtract = load_inline(
    name="elementwise_subtract",
    cpp_sources=elementwise_subtract_cpp_source,
    functions=["elementwise_subtract_hip"],
    verbose=True,
)

elementwise_add = load_inline(
    name="elementwise_add",
    cpp_sources=elementwise_add_cpp_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

global_avg_pool = load_inline(
    name="global_avg_pool",
    cpp_sources=global_avg_pool_cpp_source,
    functions=["global_avg_pool_hip"],
    verbose=True,
)

logsumexp = load_inline(
    name="logsumexp",
    cpp_sources=logsumexp_cpp_source,
    functions=["logsumexp_hip"],
    verbose=True,
)

gelu = load_inline(
    name="gelu",
    cpp_sources=gelu_cpp_source,
    functions=["gelu_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a series of operations: Gemm, Subtract, GlobalAvgPool, LogSumExp, GELU, and ResidualAdd.
    Uses custom HIP kernels for Subtract, GlobalAvgPool, LogSumExp, and GELU.
    PyTorch's nn.Linear and ResidualAdd (element-wise addition) are kept for Gemm and the final addition.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features, bias=bias).cuda()
        # Initialize the subtraction parameter and move it to the GPU
        self.subtract = nn.Parameter(torch.randn(out_features)).cuda()
        # Store references to the custom HIP operations
        self.elementwise_subtract_op = elementwise_subtract
        self.global_avg_pool_op = global_avg_pool
        self.logsumexp_op = logsumexp
        self.gelu_op = gelu
        self.elementwise_add_op = elementwise_add

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        original_x = x.clone().detach()

        # Gemm (PyTorch's optimized implementation)
        x = self.gemm(x)

        # Subtract (custom HIP kernel)
        # The subtract parameter is 1D with size out_features.
        # We need to broadcast it to match the shape of x (batch_size, out_features).
        # PyTorch's broadcasting rules allow us to directly subtract a 1D tensor from a 2D tensor.
        x = self.elementwise_subtract_op.elementwise_subtract_hip(x, self.subtract)

        # GlobalAvgPool (custom HIP kernel)
        # The output of the previous operation is (batch_size, out_features).
        # We need to average along dimension 1 (out_features) and keep the dimension.
        x = self.global_avg_pool_op.global_avg_pool_hip(x)

        # LogSumExp (custom HIP kernel)
        # The output of the previous operation is (batch_size, 1).
        # We need to apply logsumexp along dimension 1 (which is now 0 for a (batch_size, 1) tensor) and keep the dimension.
        x = self.logsumexp_op.logsumexp_hip(x)

        # GELU (custom HIP kernel)
        # The output of the previous operation is (batch_size, 1).
        # We need to apply GELU element-wise.
        x = self.gelu_op.gelu_hip(x)

        # ResidualAdd (PyTorch's optimized implementation)
        # The output of GELU is (batch_size, 1), and original_x is (batch_size, in_features).
        # PyTorch's broadcasting rules allow element-wise addition between (batch_size, 1) and (batch_size, in_features).
        x = x + original_x

        return x

batch_size = 2048
in_features = 8192
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]