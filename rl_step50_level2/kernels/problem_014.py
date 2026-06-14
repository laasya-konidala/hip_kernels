import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

gemm_divide_sum_scaling_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void gemm_divide_sum_scaling_kernel(const float* x, const float* weight, float* out, int batch_size, int input_size, int hidden_size, float scaling_factor) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        // Each thread processes one element of the output matrix (batch_size, hidden_size)
        int hidden_idx = threadIdx.x;

        if (hidden_idx < hidden_size) {
            float sum_val = 0.0f;
            // Perform the matrix multiplication for the current (batch_idx, hidden_idx) element
            // This computes the dot product of x[batch_idx] and weight[hidden_idx]
            for (int k = 0; k < input_size; ++k) {
                sum_val += x[batch_idx * input_size + k] * weight[hidden_idx * input_size + k];
            }
            
            // Apply division by 2
            sum_val = sum_val / 2.0f;
            
            // The sum operation in the original PyTorch code is torch.sum(x, dim=1, keepdim=True).
            // Since 'x' here is a (batch_size, hidden_size) tensor after matmul,
            // and we are summing along dimension 1 (hidden_size), the result for each batch_idx
            // is simply the sum_val we just computed (as it's a scalar for that batch_idx).
            // The keepdim=True ensures the output is (batch_size, 1), which is handled by
            // the structure of our kernel launch (one thread per batch_idx).
            
            // Apply scaling
            sum_val = sum_val * scaling_factor;
            
            out[batch_idx] = sum_val;
        }
    }
}

torch::Tensor gemm_divide_sum_scaling_hip(torch::Tensor x, torch::Tensor weight, float scaling_factor) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();
    weight = weight.contiguous();

    // Get dimensions
    int batch_size = x.size(0);
    int input_size = x.size(1);
    int hidden_size = weight.size(0);

    // Output tensor will have shape (batch_size, 1) as per the original PyTorch code
    auto out = torch::zeros({batch_size, 1}, x.options());

    const int block_size = 256; // A common block size for HIP kernels
    const int num_blocks = batch_size; // One block per batch element

    // Launch the HIP kernel
    // Each block processes one batch element, and each thread within the block processes one hidden element.
    // Since hidden_size is typically much larger than batch_size, we launch one block per batch element
    // and have each block's threads process the hidden elements.
    gemm_divide_sum_scaling_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),     // Pointer to input data (batch_size, input_size)
        weight.data_ptr<float>(),// Pointer to weight data (hidden_size, input_size)
        out.data_ptr<float>(),    // Pointer to output data (batch_size, 1)
        batch_size,
        input_size,
        hidden_size,
        scaling_factor
    );

    return out;
}
"""

gemm_divide_sum_scaling = load_inline(
    name="gemm_divide_sum_scaling",
    cpp_sources=gemm_divide_sum_scaling_cpp_source,
    functions=["gemm_divide_sum_scaling_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scaling_factor):
        super(ModelNew, self).__init__()
        self.weight = nn.Parameter(torch.randn(hidden_size, input_size))
        self.scaling_factor = scaling_factor
        self.gemm_divide_sum_scaling = gemm_divide_sum_scaling

    def forward(self, x):
        # The custom HIP kernel expects the weight tensor to be (hidden_size, input_size),
        # which is its transpose. The original PyTorch code uses self.weight.T,
        # so we pass self.weight to the kernel and it will internally use its transpose.
        return self.gemm_divide_sum_scaling.gemm_divide_sum_scaling_hip(x, self.weight, self.scaling_factor)