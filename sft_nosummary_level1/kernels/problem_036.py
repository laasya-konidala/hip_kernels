import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

rms_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

__global__ void rms_norm_kernel(const float* x, float* out, int batch_size, int num_features, int inner_size) {
    int batch_idx = blockIdx.x;
    if (batch_idx < batch_size) {
        float sum_sq = 0.0f;
        const int total_inner_elements = inner_size;
        const int feature_stride = total_inner_elements;

        // Sum of squares along the feature dimension for a specific batch item
        for (int i = 0; i < total_inner_elements; ++i) {
            float val = x[batch_idx * num_features * feature_stride + i];
            sum_sq += val * val;
        }

        float mean_sq = sum_sq / num_features;
        float rms_val = sqrtf(mean_sq + 1e-5f); // Adding epsilon directly in the kernel

        // Division by RMS for the specific batch item
        for (int i = 0; i < total_inner_elements; ++i) {
            out[batch_idx * num_features * feature_stride + i] = x[batch_idx * num_features * feature_stride + i] / rms_val;
        }
    }
}

torch::Tensor rms_norm_hip(torch::Tensor x, int num_features, float eps) {
    // Ensure input is on CUDA device
    if (!x.is_cuda()) {
        x = x.cuda();
    }

    // Get dimensions
    auto batch_size = x.size(0);
    auto inner_size = x.numel() / (batch_size * num_features);

    auto out = torch::empty_like(x);

    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = batch_size; // One block per batch item

    rms_norm_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        num_features,
        inner_size
    );

    return out;
}
"""

rms_norm = load_inline(
    name="rms_norm",
    cpp_sources=rms_norm_cpp_source,
    functions=["rms_norm_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Optimized model that performs RMS Normalization using a custom HIP kernel."""
    def __init__(self, num_features: int, eps: float = 1e-5):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.rms_norm_op = rms_norm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rms_norm_op.rms_norm_hip(x, self.num_features, self.eps)