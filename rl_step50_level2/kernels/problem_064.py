import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# GELU approximation kernel
gelu_approx_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For erff

__global__ void gelu_approx_kernel(const float* x, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // GELU approximation: 0.5 * x * (1 + erf(x / sqrt(2)))
        const float INV_SQRT2_F = 0.70710678118f; // 1/sqrt(2)
        out[idx] = 0.5f * x[idx] * (1.0f + erff(x[idx] * INV_SQRT2_F));
    }
}

torch::Tensor gelu_approx_hip(torch::Tensor x) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    gelu_approx_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# LeakyReLU kernel
leakyrelu_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void leakyrelu_kernel(const float* x, float* out, float negative_slope, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = x[idx];
        out[idx] = (val > 0.0f) ? val : val * negative_slope;
    }
}

torch::Tensor leakyrelu_hip(torch::Tensor x, float negative_slope) {
    auto size = x.numel();
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    leakyrelu_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), negative_slope, size);

    return out;
}
"""

# LogSumExp kernel (using reduction and parallel processing)
logsumexp_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For -FLT_MAX
#include <cmath>   // For expf, logf, fmaxf

// Shared memory reduction kernel for sum of exponentials
// This kernel assumes blockDim.x is a power of 2 for optimal performance.
__global__ void logsumexp_reduce_kernel(const float* x, float* out, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // Each thread calculates a partial sum of exponentials for its assigned elements.
        // It also keeps track of the maximum value to avoid numerical overflow.
        float max_val = -FLT_MAX;
        float sum_exp = 0.0f;
        for (int i = idx * dim; i < (idx + 1) * dim; ++i) {
            max_val = fmaxf(max_val, x[i]);
        }
        for (int i = idx * dim; i < (idx + 1) * dim; ++i) {
            sum_exp += expf(x[i] - max_val);
        }
        
        // Store the partial sum and max_val for the current block.
        // These will be used in the final reduction step.
        extern __shared__ float s_data[];
        s_data[threadIdx.x] = sum_exp;
        s_data[threadIdx.x + blockDim.x] = max_val;
        __syncthreads();
        
        // Perform parallel reduction in shared memory to sum up all partial sums.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
                s_data[threadIdx.x + blockDim.x] = fmaxf(s_data[threadIdx.x + blockDim.x], s_data[threadIdx.x + s + blockDim.x]);
            }
            __syncthreads();
        }
        
        // Only the first thread in the block calculates the final result.
        if (threadIdx.x == 0) {
            float total_sum_exp = s_data[0];
            float global_max_val = s_data[blockDim.x];
            out[idx] = logf(total_sum_exp) + global_max_val;
        }
    }
}

torch::Tensor logsumexp_hip(torch::Tensor x, int dim, bool keepdim) {
    // Ensure input is float and on CUDA
    x = x.to(torch::kFloat);
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get dimensions
    auto size = x.size(0);
    auto dim_size = x.size(dim);

    // Create output tensor
    auto out = torch::zeros({size}, x.options());
    if (keepdim) {
        out = out.unsqueeze(dim);
    }

    // Calculate grid and block dimensions for the reduction kernel
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    const int num_blocks = size; // Each block processes one row (or batch element)

    // Allocate shared memory size dynamically based on block_size
    // We need 2 * block_size floats for the reduction (sum_exp and max_val).
    size_t shared_mem_bytes = 2 * block_size * sizeof(float);

    // Launch the reduction kernel
    // The dim argument is passed as the number of elements per row/sequence.
    logsumexp_reduce_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        size,
        dim_size
    );

    return out;
}
"""

# Load the custom kernels
gelu_approx = load_inline(
    name="gelu_approx",
    cpp_sources=gelu_approx_cpp_source,
    functions=["gelu_approx_hip"],
    verbose=True,
)

leakyrelu = load_inline(
    name="leakyrelu",
    cpp_sources=leakyrelu_cpp_source,
    functions=["leakyrelu_hip"],
    verbose=True,
)

logsumexp = load_inline(
    name="logsumexp",
    cpp_sources=logsumexp_cpp_source,
    functions=["logsumexp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication (Gemm), followed by LogSumExp, LeakyReLU, 
    LeakyReLU, GELU, and GELU activations using custom HIP kernels.
    """
    def __init__(self, in_features, out_features, bias=True):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.linear = nn.Linear(in_features, out_features, bias=bias).cuda()
        
        # Store references to the custom kernels
        self.gelu_approx = gelu_approx
        self.leakyrelu = leakyrelu
        self.logsumexp = logsumexp

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Gemm (matrix multiplication)
        x = self.linear(x)

        # LogSumExp
        x = self.logsumexp.logsumexp_hip(x, dim=1, keepdim=True)
        
        # LeakyReLU (first)
        x = self.leakyrelu.leakyrelu_hip(x, negative_slope=0.01)
        
        # LeakyReLU (second)
        x = self.leakyrelu.leakyrelu_hip(x, negative_slope=0.01)
        
        # GELU (first)
        x = self.gelu_approx.gelu_approx_hip(x)
        
        # GELU (second)
        x = self.gelu_approx.gelu_approx_hip(x)
        
        return x

batch_size = 1024
in_features = 8192
out_features = 8192

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features]