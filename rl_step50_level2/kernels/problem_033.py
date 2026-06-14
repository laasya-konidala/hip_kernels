import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyPyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused scaling and element-wise addition
fused_scale_add_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void fused_scale_add_kernel(const float* input, const float* scale, float* output, int size, int scale_dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        int scale_idx = idx % scale_dim;
        output[idx] = input[idx] * scale[scale_idx];
    }
}

torch::Tensor fused_scale_add_hip(torch::Tensor input, torch::Tensor scale) {
    auto size = input.numel();
    auto scale_dim = scale.size(0);
    auto output = torch::zeros_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    fused_scale_add_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        scale.data_ptr<float>(),
        output.data_ptr<float>(),
        size,
        scale_dim
    );

    return output;
}
"""

# Load the fused scaling and element-wise addition kernel
fused_scale_add = load_inline(
    name="fused_scale_add",
    cpp_sources=fused_scale_add_cpp_source,
    functions=["fused_scale_add_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM (general matrix multiplication), applies scaling, 
    and then batch normalization using a fused HIP kernel for scaling.
    """
    def __init__(self, in_features, out_features, scale_shape, eps=1e-5, momentum=0.1):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Initialize the scale parameter and move it to the GPU
        self.scale = nn.Parameter(torch.randn(scale_shape)).cuda()
        # Initialize the batch normalization layer and move it to the GPU
        self.bn = nn.BatchNorm1d(out_features, eps=eps, momentum=momentum).cuda()
        
        # Store a reference to the fused scaling and element-wise addition kernel
        self.fused_scale_add = fused_scale_add

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        x = self.gemm(x)

        # 2. Apply the fused scaling operation
        # The output of the linear layer (x) is (batch_size, out_features).
        # The scale tensor is (out_features,).
        # The fused kernel will multiply each element of x by the corresponding element in scale.
        x = self.fused_scale_add.fused_scale_add_hip(x, self.scale)

        # 3. Perform batch normalization
        x = self.bn(x)
        
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
scale_shape = (out_features,)

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, scale_shape]