import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

hinge_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <algorithm> // For fmaxf

__global__ void hinge_loss_kernel(const float* predictions, const float* targets, float* losses, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float prediction = predictions[idx];
        float target = targets[idx];
        losses[idx] = fmaxf(0.0f, 1.0f - prediction * target);
    }
}

__global__ void mean_kernel(const float* data, float* result, int size) {
    extern __shared__ float s_data[]; 

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float thread_sum = (idx < size) ? data[idx] : 0.0f;

    s_data[threadIdx.x] = thread_sum;
    __syncthreads();

    // Perform parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        result[0] = s_data[0] / size;
    }
}

torch::Tensor hinge_loss_hip(torch::Tensor predictions, torch::Tensor targets) {
    auto size = predictions.numel();
    auto losses = torch::empty(size, predictions.options());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    hinge_loss_kernel<<<num_blocks, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        losses.data_ptr<float>(),
        size
    );

    auto mean_result = torch::zeros(1, predictions.options());
    const int shared_mem_bytes = block_size * sizeof(float);
    mean_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        losses.data_ptr<float>(),
        mean_result.data_ptr<float>(),
        size
    );

    return mean_result;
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