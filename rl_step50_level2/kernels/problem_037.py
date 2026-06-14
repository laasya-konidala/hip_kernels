import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_swish_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf

__global__ void matmul_swish_sum_kernel(const float* matmul_out_ptr, const float* bias_ptr, float* output_ptr,
                                       int batch_size, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (idx < total_elements) {
        int batch_idx = idx / out_features;
        int feature_idx = idx % out_features;

        float matmul_val = matmul_out_ptr[idx];
        float sigmoid_val = 1.0f / (1.0f + expf(-matmul_val));
        float swish_val = sigmoid_val * matmul_val;
        
        // Add bias. The bias tensor is 1D with size out_features.
        // We need to index it with feature_idx.
        float final_val = swish_val + bias_ptr[feature_idx];
        
        output_ptr[idx] = final_val;
    }
}

torch::Tensor matmul_swish_sum_hip(torch::Tensor matmul_out, torch::Tensor bias) {
    TORCH_CHECK(matmul_out.is_cuda(), "matmul_out must be on GPU");
    TORCH_CHECK(bias.is_cuda(), "bias must be on GPU");
    TORCH_CHECK(matmul_out.is_floating_point(), "matmul_out must be a floating-point tensor");
    TORCH_CHECK(bias.is_floating_point(), "bias must be a floating-point tensor");
    TORCH_CHECK(matmul_out.dtype() == torch::kFloat32, "matmul_out must be float32");
    TORCH_CHECK(bias.dtype() == torch::kFloat32, "bias must be float32");

    // Ensure matmul_out is 2D (batch_size, out_features)
    TORCH_CHECK(matmul_out.dim() == 2, "matmul_out must be a 2D tensor (batch_size, out_features)");
    // Ensure bias is 1D and its size matches out_features
    TORCH_CHECK(bias.dim() == 1, "bias must be a 1D tensor");
    TORCH_CHECK(bias.size(0) == matmul_out.size(1), "bias size must match out_features");

    int batch_size = matmul_out.size(0);
    int out_features = matmul_out.size(1);

    // Create an empty output tensor on the GPU with the same shape and data type as matmul_out
    auto output = torch::empty_like(matmul_out);

    const int block_size = 256;
    const int total_elements = batch_size * out_features;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    matmul_swish_sum_kernel<<<num_blocks, block_size>>>(
        matmul_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features
    );

    return output;
}
"""

matmul_swish_sum = load_inline(
    name="matmul_swish_sum",
    cpp_sources=matmul_swish_sum_cpp_source,
    functions=["matmul_swish_sum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication, applies a fused Swish activation and bias addition
    using a custom HIP kernel, and then normalizes with Group Normalization.
    """
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        # Initialize GroupNorm and move to GPU
        self.group_norm = nn.GroupNorm(num_groups, out_features).cuda()

        # Store a reference to the fused HIP operation
        self.fused_matmul_swish_sum = matmul_swish_sum

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Matrix multiplication
        # Output shape: (batch_size, out_features)
        x = self.matmul(x)

        # 2. Fused Swish activation and bias addition
        # The output of matmul (x) is (batch_size, out_features).
        # The bias is (out_features,). The kernel handles broadcasting.
        x = self.fused_matmul_swish_sum.fused_matmul_swish_sum_hip(x, self.bias)

        # 3. Group Normalization
        # The output of the fused kernel is (batch_size, out_features).
        # GroupNorm expects (N, C) or (N, C, L) or (N, C, H, W).
        # Since we have (batch_size, out_features), we treat out_features as channels.
        x = self.group_norm(x)
        
        return x

batch_size = 32768
in_features = 1024
out_features = 4096
num_groups = 64
bias_shape = (out_features,)

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, num_groups, bias_shape]