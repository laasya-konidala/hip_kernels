import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_scaling_residual_add_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void matmul_scaling_residual_add_kernel(
    const float* matmul_output,
    const float* original_input,
    float* output,
    int batch_size,
    int out_features,
    float scaling_factor) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = batch_size * out_features;

    if (idx < total_elements) {
        int row = idx / out_features;
        int col = idx % out_features;

        float val_matmul = matmul_output[row * out_features + col];
        float val_original = original_input[row * out_features + col];

        // x = x * scaling_factor + original_x
        output[row * out_features + col] = (val_matmul * scaling_factor) + val_original;
    }
}

torch::Tensor matmul_scaling_residual_add_hip(
    torch::Tensor matmul_output,
    torch::Tensor original_input,
    float scaling_factor) {
    
    TORCH_CHECK(matmul_output.is_cuda(), "matmul_output must be on GPU");
    TORCH_CHECK(original_input.is_cuda(), "original_input must be on GPU");
    TORCH_CHECK(matmul_output.is_floating_point(), "matmul_output must be a floating-point tensor");
    TORCH_CHECK(original_input.is_floating_point(), "original_input must be a floating-point tensor");
    TORCH_CHECK(matmul_output.dtype() == torch::kFloat32, "matmul_output must be float32");
    TORCH_CHECK(original_input.dtype() == torch::kFloat32, "original_input must be float32");

    int batch_size = matmul_output.size(0);
    int out_features = matmul_output.size(1);

    TORCH_CHECK(original_input.size(0) == batch_size, "original_input batch size must match matmul_output batch size");
    TORCH_CHECK(original_input.size(1) == out_features, "original_input features must match matmul_output features");

    auto output = torch::zeros_like(matmul_output);

    const int block_size = 256;
    const int total_elements = batch_size * out_features;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    matmul_scaling_residual_add_kernel<<<num_blocks, block_size>>>(
        matmul_output.data_ptr<float>(),
        original_input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        out_features,
        scaling_factor
    );

    return output;
}
"""

matmul_scaling_residual_add = load_inline(
    name="matmul_scaling_residual_add",
    cpp_sources=matmul_scaling_residual_add_cpp_source,
    functions=["matmul_scaling_residual_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a matrix multiplication, scaling, and residual addition
    using a custom HIP kernel for the scaling and residual addition.
    """
    def __init__(self, in_features, out_features, scaling_factor):
        super(ModelNew, self).__init__()
        self.matmul = nn.Linear(in_features, out_features).cuda()
        self.scaling_factor = scaling_factor
        self.custom_op = matmul_scaling_residual_add

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the matrix multiplication
        matmul_output = self.matmul(x)

        # 2. Store the original output of matmul (which will be used as the residual)
        original_matmul_output = matmul_output.clone().detach()

        # 3. Call the custom HIP kernel for scaling and residual addition
        # The custom kernel computes: output = (matmul_output * scaling_factor) + original_matmul_output
        final_output = self.custom_op.matmul_scaling_residual_add_hip(
            matmul_output,
            original_matmul_output,
            self.scaling_factor
        )
        
        return final_output

batch_size = 16384
in_features = 4096
out_features = 4096
scaling_factor = 0.5

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scaling_factor]