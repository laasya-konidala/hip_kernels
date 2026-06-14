import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

cumprod_cpp_source = """
#include <hip/hip_runtime.h>
#include <vector>

__global__ void cumprod_kernel(const float* x, float* out, int size, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        std::vector<int> indices(dim + 1, 0);
        int total_elements = 1;
        for (int i = 0; i <= dim; ++i) {
            total_elements *= x->shape[i];
        }

        int stride = total_elements / x->shape[dim];
        indices[dim] = idx / stride;

        float current_product = 1.0f;
        for (int i = 0; i < x->shape[dim]; ++i) {
            indices[dim] = i;
            int linear_idx = 0;
            for (int j = 0; j <= dim; ++j) {
                linear_idx += indices[j] * x->strides[j];
            }
            current_product *= x->data_ptr<float>()[linear_idx];
            if (i == idx % x->shape[dim]) {
                out[linear_idx] = current_product;
            }
        }
    }
}

torch::Tensor cumprod_hip(torch::Tensor x, int dim) {
    auto size = x.numel();
    auto out = torch::empty_like(x);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    cumprod_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), size, dim);

    return out;
}
"""

cumprod = load_inline(
    name="cumprod",
    cpp_sources=cumprod_cpp_source,
    functions=["cumprod_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, dim):
        super(ModelNew, self).__init__()
        self.dim = dim
        self.cumprod = cumprod

    def forward(self, x):
        return self.cumprod.cumprod_hip(x, self.dim)