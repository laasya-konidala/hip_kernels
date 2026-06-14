import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

hinge_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float prediction = predictions[idx];
        float target = targets[idx];
        float loss = 1.0f - prediction * target;
        output[idx] = (loss > 0.0f) ? loss : 0.0f;
    }
}

__global__ void mean_kernel(const float* input, float* output, int size) {
    extern __shared__ float s_data[];
    s_data[threadIdx.x] = input[idx];
    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        output[0] = s_data[0] / size;
    }
}

torch::Tensor hinge_loss_hip(torch::Tensor predictions, torch::Tensor targets) {
    TORCH_CHECK(predictions.is_cuda(), "Predictions must be on GPU");
    TORCH_CHECK(targets.is_cuda(), "Targets must be on GPU");
    TORCH_CHECK(predictions.is_floating_point(), "Predictions must be floating-point");
    TORCH_CHECK(targets.is_floating_point(), "Targets must be floating-point");
    TORCH_CHECK(predictions.dtype() == torch::kFloat32, "Predictions must be float32");
    TORCH_CHECK(targets.dtype() == torch::kFloat32, "Targets must be float32");

    int size = predictions.numel();
    auto output = torch::zeros_like(predictions);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hinge_loss_kernel<<<num_blocks, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        output.data_ptr<float>(),
        size
    );

    // Calculate mean using a custom reduction kernel
    float* mean_output_ptr = (float*)malloc(sizeof(float));
    mean_kernel<<<1, block_size, block_size * sizeof(float)>>>(
        output.data_ptr<float>(),
        mean_output_ptr,
        size
    );

    return torch::tensor(*mean_output_ptr, predictions.options());
}
"""

hinge_loss = load_inline(
    name="hinge_loss",
    cpp_sources=hinge_loss_cpp_source,
    functions=["hinge_loss_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hinge_loss = hinge_loss

    def forward(self, predictions, targets):
        return self.hinge_loss.hinge_loss_hip(predictions, targets)