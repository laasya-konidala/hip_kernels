import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from itertools import repeat
import collections.abc

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for element-wise addition
elementwise_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

// PyTorch wrapper for element-wise addition
torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise addition HIP kernel
elementwise_add = load_inline(
    name="elementwise_add",
    cpp_sources=elementwise_add_cpp_source,
    functions=["elementwise_add_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise multiplication
elementwise_mul_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_mul_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] * b[idx];
    }
}

// PyTorch wrapper for element-wise multiplication
torch::Tensor elementwise_mul_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_mul_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise multiplication HIP kernel
elementwise_mul = load_inline(
    name="elementwise_mul",
    cpp_sources=elementwise_mul_cpp_source,
    functions=["elementwise_mul_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise division
elementwise_div_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_div_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] / b[idx];
    }
}

// PyTorch wrapper for element-wise division
torch::Tensor elementwise_div_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_div_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise division HIP kernel
elementwise_div = load_inline(
    name="elementwise_div",
    cpp_sources=elementwise_div_cpp_source,
    functions=["elementwise_div_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise maximum
elementwise_max_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_max_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(a[idx], b[idx]);
    }
}

// PyTorch wrapper for element-wise maximum
torch::Tensor elementwise_max_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_max_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise maximum HIP kernel
elementwise_max = load_inline(
    name="elementwise_max",
    cpp_sources=elementwise_max_cpp_source,
    functions=["elementwise_max_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise minimum
elementwise_min_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void elementwise_min_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fminf(a[idx], b[idx]);
    }
}

// PyTorch wrapper for element-wise minimum
torch::Tensor elementwise_min_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_min_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise minimum HIP kernel
elementwise_min = load_inline(
    name="elementwise_min",
    cpp_sources=elementwise_min_cpp_source,
    functions=["elementwise_min_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise square root
elementwise_sqrt_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For sqrtf

__global__ void elementwise_sqrt_kernel(const float* a, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = sqrtf(a[idx]);
    }
}

// PyTorch wrapper for element-wise square root
torch::Tensor elementwise_sqrt_hip(torch::Tensor a) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_sqrt_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise square root HIP kernel
elementwise_sqrt = load_inline(
    name="elementwise_sqrt",
    cpp_sources=elementwise_sqrt_cpp_source,
    functions=["elementwise_sqrt_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise exponential
elementwise_exp_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For expf

__global__ void elementwise_exp_kernel(const float* a, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = expf(a[idx]);
    }
}

// PyTorch wrapper for element-wise exponential
torch::Tensor elementwise_exp_hip(torch::Tensor a) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_exp_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise exponential HIP kernel
elementwise_exp = load_inline(
    name="elementwise_exp",
    cpp_sources=elementwise_exp_cpp_source,
    functions=["elementwise_exp_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise natural logarithm
elementwise_log_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For logf

__global__ void elementwise_log_kernel(const float* a, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = logf(a[idx]);
    }
}

// PyTorch wrapper for element-wise natural logarithm
torch::Tensor elementwise_log_hip(torch::Tensor a) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_log_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise natural logarithm HIP kernel
elementwise_log = load_inline(
    name="elementwise_log",
    cpp_sources=elementwise_log_cpp_source,
    functions=["elementwise_log_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise power
elementwise_pow_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For powf

__global__ void elementwise_pow_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = powf(a[idx], b[idx]);
    }
}

// PyTorch wrapper for element-wise power
torch::Tensor elementwise_pow_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_pow_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise power HIP kernel
elementwise_pow = load_inline(
    name="elementwise_pow",
    cpp_sources=elementwise_pow_cpp_source,
    functions=["elementwise_pow_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise absolute value
elementwise_abs_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For fabsf

__global__ void elementwise_abs_kernel(const float* a, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fabsf(a[idx]);
    }
}

// PyTorch wrapper for element-wise absolute value
torch::Tensor elementwise_abs_hip(torch::Tensor a) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_abs_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise absolute value HIP kernel
elementwise_abs = load_inline(
    name="elementwise_abs",
    cpp_sources=elementwise_abs_cpp_source,
    functions=["elementwise_abs_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise sine
elementwise_sin_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For sinf

__global__ void elementwise_sin_kernel(const float* a, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = sinf(a[idx]);
    }
}

// PyTorch wrapper for element-wise sine
torch::Tensor elementwise_sin_hip(torch::Tensor a) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_sin_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise sine HIP kernel
elementwise_sin = load_inline(
    name="elementwise_sin",
    cpp_sources=elementwise_sin_cpp_source,
    functions=["elementwise_sin_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise cosine
elementwise_cos_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For cosf

__global__ void elementwise_cos_kernel(const float* a, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = cosf(a[idx]);
    }
}

// PyTorch wrapper for element-wise cosine
torch::Tensor elementwise_cos_hip(torch::Tensor a) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_cos_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}
"""

# Load the element-wise cosine HIP kernel
elementwise_cos = load_inline(
    name="elementwise_cos",
    cpp_sources=elementwise_cos_cpp_source,
    functions=["elementwise_cos_hip"],
    verbose=True,
)

# Define the HIP kernel for element-wise tangent
elementwise_tan_cpp_source = """
#include <hip/hip_runtime.h>
#include <math.h> // For tanf

__global__ void elementwise_tan_kernel(const float* a, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx