import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

bmm_instance_norm_sum_residual_add_multiply_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for Instance Normalization, element-wise Sum (Residual Add), and element-wise Multiplication.
// It processes 2D tensors (N, M).
// For each row (batch element), it calculates mean and variance over the M dimension,
// normalizes the row, then adds a residual row (y), and finally multiplies by another row (y).
__global__ void fused_instance_norm_sum_residual_add_multiply_kernel(const float* x, const float* y, float* out, int N, int M) {
    // Each block processes one row (batch element)
    int n_idx = blockIdx.x; // Batch index

    if (n_idx < N) {
        // Offset for the current batch item's data
        long long offset = (long long)n_idx * M;

        // Shared memory for reduction.
        // The size is passed via the third argument to the kernel launch (shared_mem_bytes).
        extern __shared__ float s_data[];

        // --- Pass 1: Calculate sum for mean ---
        float thread_partial_sum = 0.0f;
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            thread_partial_sum += x[offset + m_idx];
        }

        s_data[threadIdx.x] = thread_partial_sum;
        __syncthreads(); // Ensure all partial sums are written to shared memory

        // Perform parallel reduction in shared memory to get total sum for the row.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        float mean_val;
        // Only the first thread in the block calculates the final mean and stores it
        if (threadIdx.x == 0) {
            mean_val = s_data[0] / M;
            s_data[0] = mean_val; // Store the computed mean in shared memory for all threads to access
        }
        __syncthreads(); // Ensure the mean_val is available to all threads in the block
        mean_val = s_data[0]; // All threads read the mean from shared memory


        // --- Pass 2: Calculate sum of squared differences for variance ---
        float thread_partial_sum_sq_diff = 0.0f;
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            float val = x[offset + m_idx];
            thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
        }

        s_data[threadIdx.x] = thread_partial_sum_sq_diff; // Overwrite previous sum with sum_sq_diff
        __syncthreads(); // Ensure all partial sum_sq_diffs are written to shared memory

        // Perform parallel reduction in shared memory to get total sum of squared differences.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
            }
            __syncthreads(); // Synchronize after each step of reduction
        }

        float std_dev_val;
        // Only the first thread in the block calculates the final std_dev and stores it
        if (threadIdx.x == 0) {
            float variance_val = s_data[0] / M;
            std_dev_val = sqrtf(variance_val); // Using sqrtf for float precision
            s_data[0] = std_dev_val; // Store the computed std_dev in shared memory for all threads to access
        }
        __syncthreads(); // Ensure the std_dev_val is available to all threads in the block
        std_dev_val = s_data[0]; // All threads read the std_dev from shared memory


        // --- Pass 3: Normalize, Add Residual, and Multiply ---
        for (int m_idx = threadIdx.x; m_idx < M; m_idx += blockDim.x) {
            long long current_global_idx = offset + m_idx;
            float x_val = x[current_global_idx];
            float y_val = y[current_global_idx]; // y is used for both residual add and multiplication

            float normalized_x = (x_val - mean_val) / std_dev_val;
            float added_residual = normalized_x + y_val; // Residual add with y
            float final_output = added_residual * y_val; // Multiply by y

            out[current_global_idx] = final_output;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_instance_norm_sum_residual_add_multiply_hip(torch::Tensor x, torch::Tensor y) {
    // Basic checks for tensor properties before kernel launch
    TORCH_CHECK(x.is_cuda(), "Input tensor x must be on GPU");
    TORCH_CHECK(y.is_cuda(), "Input tensor y must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor x must be a floating-point type");
    TORCH_CHECK(y.is_floating_point(), "Input tensor y must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor x must be float32");
    TORCH_CHECK(y.dtype() == torch::kFloat32, "Input tensor y must be float32");
    TORCH_CHECK(x.dim() == 2, "Input tensor x must be 2-dimensional (N, M)");
    TORCH_CHECK(y.dim() == 2, "Input tensor y must be 2-dimensional (N, M)");
    TORCH_CHECK(x.sizes() == y.sizes(), "Input tensors x and y must have the same shape");

    // Get dimensions of the input tensors
    int N = x.size(0); // batch_size
    int M = x.size(1); // features/output_size

    // Create an empty output tensor on the GPU with the same shape and data type as the input 'x'
    torch::Tensor out = torch::empty_like(x);

    // Each block processes one row (batch element). So, num_blocks = N.
    int num_blocks = N;
    const int block_size = 256; 

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    // It specifies the size of the shared memory array that each block will use.
    fused_instance_norm_sum_residual_add_multiply_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        x.data_ptr<float>(),     // Pointer to the input tensor data (output of BMM)
        y.data_ptr<float>(),    // Pointer to the residual tensor data (for addition and multiplication)
        out.data_ptr<float>(),    // Pointer to the output tensor data
        N,                       // Batch size
        M                         // Features/output size
    );

    return out;
}
"""

fused_instance_norm_sum_residual_add_multiply = load_inline(
    name="fused_instance_norm_sum_residual_add_multiply",
    cpp_sources=bmm_instance_norm_sum_residual_add_multiply_cpp_source,
    functions=["fused_instance_norm_sum_residual_add_multiply_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.bmm = nn.Linear(in_features, out_features).cuda()
        # Store the fused operation loaded from the HIP source
        self.fused_op = fused_instance_norm_sum_residual_add_multiply

    def forward(self, x, y):
        # Ensure the input tensors are on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()
        if not y.is_cuda:
            y = y.cuda()

        # 1. Perform the batch matrix multiplication (BMM)
        # Output shape: (batch_size, out_features)
        x = self.bmm(x)

        # 2. Call the fused HIP kernel for Instance Normalization,
        #    element-wise Sum (Residual Add), and element-wise Multiplication.
        #    This replaces:
        #    x = self.instance_norm(x.unsqueeze(1).unsqueeze(1)).squeeze(1).squeeze(1)
        #    x = x + y
        #    x = x * y
        x = self.fused_op.fused_instance_norm_sum_residual_add_multiply_hip(x, y)
        
        return x

batch_size = 1024  # Increased batch size
in_features = 8192  # Increased input features
out_features = 8192  # Increased output features

def get_inputs():
    return [torch.rand(batch_size, in_features), torch.rand(batch_size, out_features)]

def get_init_inputs():
    return [in_features, out_features]