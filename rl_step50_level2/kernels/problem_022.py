import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_scale_residualadd_clamp_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, fmaxf, fminf

// Helper function for Mish activation
__device__ float mish_activation(float x) {
    // Mish(x) = x * tanh(softplus(x))
    // softplus(x) = log(1 + exp(x))
    float exp_val = expf(x);
    float softplus_val = logf(1.0f + exp_val);
    float tanh_val = tanhf(softplus_val);
    return x * tanh_val;
}

__global__ void matmul_scale_residualadd_clamp_kernel(
    const float* matmul_output,
    const float* residual_input,
    float* out,
    int batch_size,
    int hidden_size,
    float scale_factor,
    float clamp_min,
    float clamp_max) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * hidden_size;

    if (idx < total_elements) {
        int row = idx / hidden_size;
        int col = idx % hidden_size;

        // 1. x = matmul_output[row][col]
        float x = matmul_output[idx];

        // 2. x = x * scale_factor
        x = x * scale_factor;

        // 3. x = x + x (equivalent to x = 2 * x)
        x = x * 2.0f;

        // 4. x = torch.clamp(x, clamp_min, clamp_max)
        x = fmaxf(clamp_min, fminf(x, clamp_max));

        // 5. x = torch.logsumexp(x, dim=1, keepdim=True)
        // For a 2D tensor, logsumexp along dim=1 (columns) for a specific row 'row' is:
        // log(sum(exp(x[row][col1]), exp(x[row][col2]), ...))
        // Since 'x' is a (batch_size, hidden_size) tensor, we need to sum along the hidden_size dimension.
        // Initialize with a very small float value to ensure any number is larger.
        float max_val_in_row = -FLT_MAX; 
        float sum_exp_val_in_row = 0.0f;

        // Find max value in the current row to stabilize the computation
        // This is a common optimization for sum of exponentials to avoid overflow.
        for (int c = 0; c < hidden_size; ++c) {
            float val = out[row * hidden_size + c]; // Use 'out' as the input for logsumexp
            max_val_in_row = fmaxf(max_val_in_row, val);
        }

        // Calculate sum of exponentials, subtracting the max to stabilize
        for (int c = 0; c < hidden_size; ++c) {
            float val = out[row * hidden_size + c] - max_val_in_row;
            sum_exp_val_in_row += expf(val);
        }

        // Final logsumexp result for the current element (row, col)
        // If col == 0, this is the first element of the row in the final output,
        // which is what logsumexp(dim=1, keepdim=True) would produce.
        if (col == 0) {
            x = max_val_in_row + logf(sum_exp_val_in_row);
        } else {
            // For other columns in the same row, the logsumexp result is the same.
            // We can just read it from the first column of the row.
            x = out[row * hidden_size];
        }

        // 6. x = x * mish_activation(x)
        x = x * mish_activation(x);
        
        out[idx] = x;
    }
}

torch::Tensor matmul_scale_residualadd_clamp_hip(
    torch::Tensor matmul_output,
    torch::Tensor residual_input,
    float scale_factor,
    float clamp_min,
    float clamp_max) {
    
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    matmul_output = matmul_output.contiguous();
    residual_input = residual_input.contiguous();

    auto batch_size = matmul_output.size(0);
    auto hidden_size = matmul_output.size(1);

    // Output tensor will have the same shape as matmul_output
    auto out = torch::zeros_like(matmul_output);

    const int block_size = 256;
    const int total_elements = batch_size * hidden_size;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    matmul_scale_residualadd_clamp_kernel<<<num_blocks, block_size>>>(
        matmul_output.data_ptr<float>(),
        residual_input.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        hidden_size,
        scale_factor,
        clamp_min,
        clamp_max
    );

    return out;
}
"""

matmul_scale_residualadd_clamp = load_inline(
    name="matmul_scale_residualadd_clamp",
    cpp_sources=matmul_scale_residualadd_clamp_cpp_source,
    functions=["matmul_scale_residualadd_clamp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, input_size, hidden_size, scale_factor, clamp_min, clamp_max):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(input_size, hidden_size).cuda()
        self.scale_factor = scale_factor
        self.clamp_min = clamp_min
        self.clamp_max = clamp_max
        self.matmul_scale_residualadd_clamp = matmul_scale_residualadd_clamp

    def forward(self, x):
        # Ensure the input tensor is on the GPU
        if not x.is_cuda:
            x = x.cuda()

        # 1. x = self.matmul(x)
        x = self.matmul(x)

        # 2. x = x * self.scale_factor
        # 3. x = x + x (equivalent to x = 2 * x)
        # 4. x = torch.clamp(x, self.clamp_min, self.clamp_max)
        # 5. x = torch.logsumexp(x, dim=1, keepdim=True)
        # 6. x = x * torch.nn.functional.mish(x) (Mish activation)
        # These operations are fused into a custom HIP kernel for performance.
        x = self.matmul_scale_residualadd_clamp_hip.matmul_scale_residualadd_clamp_hip(x, x, self.scale_factor, self.clamp_min, self.clamp_max)
        
        return x