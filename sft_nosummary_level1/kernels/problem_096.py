import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

smooth_l1_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fabsf

__global__ void smooth_l1_loss_kernel(const float* predictions, const float* targets, float* losses, int size, float delta) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float diff = predictions[idx] - targets[idx];
        float abs_diff = fabsf(diff);
        if (abs_diff <= delta) {
            losses[idx] = 0.5f * diff * diff;
        } else {
            losses[idx] = delta * (abs_diff - 0.5f * delta);
        }
    }
}

__global__ void mean_kernel(const float* data, float* result, int size) {
    extern __shared__ float s_data[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float thread_sum = 0.0f;
    if (idx < size) {
        thread_sum = data[idx];
    }

    s_data[threadIdx.x] = thread_sum;
    __syncthreads();

    // Perform parallel reduction using shared memory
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

torch::Tensor smooth_l1_loss_hip(torch::Tensor predictions, torch::Tensor targets, float delta) {
    auto size = predictions.numel();
    auto losses = torch::empty_like(predictions);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    smooth_l1_loss_kernel<<<num_blocks, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        losses.data_ptr<float>(),
        size,
        delta
    );

    // Calculate mean of losses
    auto mean_result = torch::zeros({1}, predictions.options());
    const int mean_block_size = 256;
    const int mean_num_blocks = (num_blocks + mean_block_size - 1) / mean_block_size;
    const int shared_mem_bytes = mean_block_size * sizeof(float);

    mean_kernel<<<mean_num_blocks, mean_block_size, shared_mem_bytes>>>(
        losses.data_ptr<float>(),
        mean_result.data_ptr<float>(),
        num_blocks
    );

    return mean_result;
}
"""

smooth_l1_loss = load_inline(
    name="smooth_l1_loss",
    cpp_sources=smooth_l1_loss_cpp_source,
    functions=["smooth_l1_loss_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.smooth_l1_loss = smooth_l1_loss

    def forward(self, predictions, targets):
        # Default delta for torch.nn.functional.smooth_l1_loss is 1.0
        return self.smooth_l1_loss.smooth_l1_loss_hip(predictions, targets, 1.0)