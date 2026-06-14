import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_batchnorm_biasadd_divide_swish_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf

// Fused kernel for element-wise bias addition, division by a scalar, and Swish activation.
// This kernel operates element-wise on the input tensor.
__global__ void fused_bias_divide_swish_kernel(
    const float* input,
    const float* bias,
    float* output,
    int size,
    float divide_value,
    float beta) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float val = input[idx];
        
        // 1. Element-wise bias addition
        // The bias tensor is 1-dimensional and its value is broadcasted.
        // We assume bias[0] is the scalar to be added.
        val = val + bias[0];

        // 2. Element-wise division by a scalar
        // The division_value is a scalar.
        if (divide_value != 0.0f) {
            val = val / divide_value;
        } else {
            // Handle division by zero, e.g., by setting to infinity or a large number.
            // PyTorch typically returns inf for 0/0 in floating-point division.
            val = (val == 0.0f) ? INFINITY : NAN;
        }

        // 3. Swish activation: x * sigmoid(x)
        // sigmoid(x) = 1 / (1 + exp(-x))
        // The beta parameter for the Swish activation is a scalar.
        float sigmoid_val = 1.0f / (1.0f + expf(-beta * val));
        val = val * sigmoid_val;
        
        output[idx] = val;
    }
}

// Fused kernel for Batch Normalization.
// This kernel computes the mean and variance over the entire batch (N) and features (C),
// then normalizes the input using these statistics and the provided gamma and beta parameters.
__global__ void fused_batchnorm_kernel(
    const float* input,
    float* output,
    float* running_mean,
    float* running_var,
    const float* gamma,
    const float* beta,
    float eps,
    float momentum,
    int N, // batch_size
    int C, // out_features
    int L) { // length of each flattened feature vector (N * L = total elements per feature)
    
    // Each block processes one feature channel (C).
    int c_idx = blockIdx.x;

    if (c_idx < C) {
        // Calculate the total number of elements in the current feature channel.
        // Each feature channel has N * L elements.
        int channel_size = N * L;

        // Dynamically allocated shared memory for reduction.
        // s_data[0...blockDim.x-1] will be used for reduction sums.
        extern __shared__ float s_data[];

        // --- Pass 1: Calculate sum for mean ---
        float thread_partial_sum = 0.0f;
        for (int i = threadIdx.x; i < channel_size; i += blockDim.x) {
            thread_partial_sum += input[i + c_idx * channel_size];
        }

        s_data[threadIdx.x] = thread_partial_sum;
        __syncthreads();

        // Perform parallel reduction in shared memory to get the total sum for the current feature.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float mean_val;
        // Only the first thread in the block calculates the final mean and writes it to global memory.
        if (threadIdx.x == 0) {
            mean_val = s_data[0] / channel_size;
            running_mean[c_idx] = momentum * running_mean[c_idx] + (1.0f - momentum) * mean_val;
        }
        __syncthreads(); // Ensure all threads have the updated running_mean[c_idx]
        mean_val = running_mean[c_idx]; // All threads read the mean from global memory


        // --- Pass 2: Calculate sum of squared differences for variance ---
        float thread_partial_sum_sq_diff = 0.0f;
        for (int i = threadIdx.x; i < channel_size; i += blockDim.x) {
            float val = input[i + c_idx * channel_size];
            thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
        }

        s_data[threadIdx.x] = thread_partial_sum_sq_diff;
        __syncthreads();

        // Perform parallel reduction in shared memory to get the total sum of squared differences.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads();
        }

        float var_val;
        // Only the first thread in the block calculates the final variance and writes it to global memory.
        if (threadIdx.x == 0) {
            var_val = s_data[0] / channel_size;
            running_var[c_idx] = momentum * running_var[c_idx] + (1.0f - momentum) * var_val;
        }
        __syncthreads(); // Ensure all threads have the updated running_var[c_idx]
        var_val = running_var[c_idx]; // All threads read the variance from global memory


        // --- Pass 3: Normalize and apply affine transformation ---
        float std_dev_val = sqrtf(var_val + eps);
        for (int i = threadIdx.x; i < channel_size; i += blockDim.x) {
            float val = input[i + c_idx * channel_size];
            float normalized_val = (val - mean_val) / std_dev_val;
            // Apply affine transformation: gamma * normalized_val + beta
            // gamma and beta are 1-dimensional and broadcasted.
            output[i + c_idx * channel_size] = gamma[c_idx] * normalized_val + beta[c_idx];
        }
    }
}

// PyTorch wrapper for fused_batchnorm_kernel
torch::Tensor fused_batchnorm_hip(
    torch::Tensor input,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    float eps,
    float momentum) {
    
    // Ensure tensors are on the same device and are contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    input = input.contiguous();
    running_mean = running_mean.contiguous();
    running_var = running_var.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    // Get dimensions of the input tensor.
    // Expected shape: (N, C, L) where N is batch_size, C is out_features, and L is the length of each flattened feature vector.
    int N = input.size(0); // batch_size
    int C = input.size(1); // out_features
    int L = input.numel() / (N * C); // length of each flattened feature vector

    // Create an empty output tensor on the same device and with the same data type as the input.
    auto output = torch::empty_like(input);

    // Each block processes one feature channel (C).
    int num_blocks = C;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    size_t shared_mem_bytes = block_size * sizeof(float); // For reduction sums

    // Launch the HIP kernel
    fused_batchnorm_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        eps,
        momentum,
        N,
        C,
        L
    );

    return output;
}

// PyTorch wrapper for fused_bias_divide_swish_kernel
torch::Tensor fused_bias_divide_swish_hip(
    torch::Tensor input,
    torch::Tensor bias,
    float divide_value,
    float beta) {
    
    // Ensure tensors are on the same device and are contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    input = input.contiguous();
    bias = bias.contiguous();

    // Get the total number of elements in the input tensor.
    int size = input.numel();

    // Create an empty output tensor on the same device and with the same data type as the input.
    auto output = torch::empty_like(input);

    // Calculate grid and block dimensions for kernel launch.
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = (size + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_bias_divide_swish_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        divide_value,
        beta
    );

    return output;
}
"""

fused_ops = load_inline(
    name="fused_matmul_batchnorm_biasadd_divide_swish",
    cpp_sources=matmul_batchnorm_biasadd_divide_swish_cpp_source,
    functions=["fused_batchnorm_hip", "fused_bias_divide_swish_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a matrix multiplication, then a fused Batch Normalization,
    element-wise bias addition, division by a scalar, and Swish activation using custom HIP kernels."""
    def __init__(self, in_features, out_features, bn_eps=1e-5, bn_momentum=0.1, bias_shape=(1,), divide_value=1.0):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        # Initialize BatchNorm1d and move it to the GPU
        self.bn = nn.BatchNorm1d(out_features, eps=bn_eps, momentum=bn_momentum).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.divide_value = divide_value
        self.beta = 1.0 # Beta for Swish activation (default is 1.0, which simplifies to x * sigmoid(x))
        
        # Store references to the fused HIP operations
        self.fused_batchnorm_op = fused_ops.fused_batchnorm_hip
        self.fused_bias_divide_swish_op = fused_ops.fused_bias_divide_swish_hip

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication
        # Output shape: (batch_size, out_features)
        x = self.matmul(x)

        # 2. Fused Batch Normalization
        # PyTorch's BatchNorm1d expects running_mean and running_var to be 1D tensors of size (out_features,)
        # gamma (weight) and beta (bias) are also 1D tensors of size (out_features,)
        # We need to ensure these parameters are on the GPU before passing them to the kernel.
        x = self.fused_batchnorm_op(
            x,
            self.bn.running_mean.cuda(),
            self.bn.running_var.cuda(),
            self.bn.weight.cuda(),
            self.bn.bias.cuda(),
            self.bn.eps,
            self.bn.momentum
        )

        # 3. Fused element-wise bias addition, division by a scalar, and Swish activation
        # The bias tensor is 1-dimensional and its value is broadcasted.
        # The divide_value is a scalar.
        # The beta parameter for the Swish activation is a scalar.
        x = self.fused_bias_divide_swish_op(
            x,
            self.bias,
            self.divide_value,
            self.beta
        )
        
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
bn_eps = 1e-5
bn_momentum = 0.1
bias_shape = (1,)
divide_value = 1.0

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, bn_eps, bn_momentum, bias_shape, divide_value]