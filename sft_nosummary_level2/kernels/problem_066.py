import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_dropout_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf
#include <curand_kernel.h> // For curand_uniform

__global__ void matmul_dropout_softmax_kernel(
    const float* input, const float* weight, float* output,
    int batch_size, int in_features, int out_features, float dropout_p, unsigned long long seed) {

    // Each thread computes one row of the output matrix
    int batch_idx = blockIdx.x;

    if (batch_idx < batch_size) {
        // Shared memory for reduction (softmax denominator)
        extern __shared__ float s_sum_exp[];

        // Offset for the current batch item in global memory
        long long input_offset = batch_idx * in_features;
        long long output_offset = batch_idx * out_features;

        // Step 1: Perform matrix multiplication (output = input @ weight.T)
        // Initialize partial sum for the current thread
        float thread_partial_sum[out_features];
        #pragma unroll
        for (int j = 0; j < out_features; ++j) {
            thread_partial_sum[j] = 0.0f;
        }

        // Loop through input features to accumulate dot products
        #pragma unroll
        for (int k = 0; k < in_features; ++k) {
            float input_val = input[input_offset + k];
            #pragma unroll
            for (int j = 0; j < out_features; ++j) {
                thread_partial_sum[j] += input_val * weight[k * out_features + j];
            }
        }

        // Store thread's partial sums into global memory
        #pragma unroll
        for (int j = 0; j < out_features; ++j) {
            output[output_offset + j] = thread_partial_sum[j];
        }

        // Synchronize threads in the block
        __syncthreads();

        // Step 2: Apply Dropout (inverted dropout for training)
        // Initialize CURAND state for dropout
        curandStatePhilox4_32_10_t state;
        curand_init(seed, batch_idx, 0, &state);

        // Loop through output features to apply dropout mask
        #pragma unroll
        for (int j = 0; j < out_features; ++j) {
            float val = output[output_offset + j];
            float rand_val = curand_uniform(&state);
            if (rand_val < dropout_p) {
                output[output_offset + j] = 0.0f;
            } else {
                output[output_offset + j] = val / (1.0f - dropout_p);
            }
        }

        // Synchronize threads in the block
        __syncthreads();

        // Step 3: Compute Softmax (numerically stable version)
        // Find the maximum value for numerical stability
        float max_val = -INFINITY;
        #pragma unroll
        for (int j = 0; j < out_features; ++j) {
            max_val = fmaxf(max_val, output[output_offset + j]);
        }

        // Synchronize threads in the block
        __syncthreads();

        // Compute exponentials and partial sums for reduction
        float thread_partial_exp_sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < out_features; ++j) {
            output[output_offset + j] = expf(output[output_offset + j] - max_val);
            thread_partial_exp_sum += output[output_offset + j];
        }

        // Store thread's partial sum of exponentials into shared memory
        s_sum_exp[threadIdx.x] = thread_partial_exp_sum;
        __syncthreads();

        // Perform parallel reduction in shared memory to get total sum of exponentials
        // This assumes blockDim.x is a power of 2 for optimal performance
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_sum_exp[threadIdx.x] += s_sum_exp[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Only the first thread in the block writes the final sum of exponentials
        if (threadIdx.x == 0) {
            s_sum_exp[0] = s_sum_exp[0]; // This line is just to ensure the sum is written back to shared memory
        }
        __syncthreads();

        // Final step: Divide by the total sum of exponentials to get softmax values
        float total_sum_exp = s_sum_exp[0];
        #pragma unroll
        for (int j = 0; j < out_features; ++j) {
            output[output_offset + j] /= total_sum_exp;
        }
    }
}

torch::Tensor matmul_dropout_softmax_hip(
    torch::Tensor input, torch::Tensor weight, float dropout_p, unsigned long long seed) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = weight.size(0); // weight is (out_features, in_features)

    // Create output tensor
    auto output = torch::empty({batch_size, out_features}, input.options());

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = batch_size;

    // Calculate dynamic shared memory size required for reduction
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    hipLaunchKernelGGL(matmul_dropout_softmax_kernel,
                       dim3(num_blocks), dim3(block_size), shared_mem_bytes, 0,
                       input.data_ptr<float>(),
                       weight.data_ptr<float>(),
                       output.data_ptr<float>(),
                       batch_size, in_features, out_features, dropout_p, seed);

    return output;
}
"""

matmul_dropout_softmax = load_inline(
    name="matmul_dropout_softmax",
    cpp_sources=matmul_dropout_softmax_cpp_source,
    functions=["matmul_dropout_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, dropout_p):
        super(ModelNew, self).__init__()
        # Initialize the linear layer weights and move them to the GPU
        self.weight = nn.Parameter(torch.randn(out_features, in_features)).cuda()
        self.dropout_p = dropout_p
        self.seed_counter = 0 # To ensure different seeds for each forward pass

    def forward(self, x):
        # Ensure the input tensor is on the GPU
        if not x.is_cuda:
            x = x.cuda()

        # Get a unique seed for the current forward pass
        current_seed = self.seed_counter
        self.seed_counter += 1

        # Call the fused HIP kernel
        return matmul_dropout_softmax.matmul_dropout_softmax_hip(x, self.weight, self.dropout_p, current_seed)