import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

max_pooling_1d_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void max_pooling_1d_kernel(
    const float* x,
    float* out,
    int batch_size,
    int num_features,
    int sequence_length,
    int output_sequence_length,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool return_indices,
    int* indices_out) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size * num_features * output_sequence_length) {
        int b = idx / (num_features * output_sequence_length);
        int c = (idx / output_sequence_length) % num_features;
        int w_out = idx % output_sequence_length;

        float max_val = -FLT_MAX;
        int max_idx = -1;

        for (int k = 0; k < kernel_size; ++k) {
            int w_in = w_out * stride - padding + k * dilation;
            if (w_in >= 0 && w_in < sequence_length) {
                float val = x[b * num_features * sequence_length + c * sequence_length + w_in];
                if (val > max_val) {
                    max_val = val;
                    max_idx = w_in;
                }
            }
        }

        out[idx] = max_val;
        if (return_indices) {
            indices_out[idx] = max_idx;
        }
    }
}

std::vector<torch::Tensor> max_pooling_1d_hip(
    torch::Tensor x,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool return_indices) {

    auto batch_size = x.size(0);
    auto num_features = x.size(1);
    auto sequence_length = x.size(2);

    // Calculate output sequence length
    int output_sequence_length = (sequence_length + 2 * padding - dilation * (kernel_size - 1) - 1) / stride + 1;

    auto out = torch::empty({batch_size, num_features, output_sequence_length}, x.options());

    std::vector<torch::Tensor> results = {out};
    if (return_indices) {
        auto indices_out = torch::empty({batch_size, num_features, output_sequence_length}, x.options().dtype(torch::kInt));
        results.push_back(indices_out);
    }

    const int block_size = 256;
    const int total_elements = batch_size * num_features * output_sequence_length;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    hipLaunchKernelGGL(max_pooling_1d_kernel,
                       dim3(num_blocks),
                       dim3(block_size),
                       0,
                       0,
                       x.data_ptr<float>(),
                       out.data_ptr<float>(),
                       batch_size,
                       num_features,
                       sequence_length,
                       output_sequence_length,
                       kernel_size,
                       stride,
                       padding,
                       dilation,
                       return_indices,
                       return_indices ? results[1].data_ptr<int>() : nullptr);

    return results;
}
"""

max_pooling_1d = load_inline(
    name="max_pooling_1d",
    cpp_sources=max_pooling_1d_cpp_source,
    functions=["max_pooling_1d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.max_pooling_1d = max_pooling_1d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_pooling_1d.max_pooling_1d_hip(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.return_indices
        )[0]