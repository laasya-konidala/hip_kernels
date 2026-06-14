import os
import torch
import torch.nn as nn
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

mse_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaf

__global__ void mse_loss_kernel(const float* predictions, const float* targets, float* sum_sq_diff, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float diff = predictions[idx] - targets[idx];
        // Use fmaf for potential performance gain in fused multiply-add
        sum_sq_diff[idx] = fmaf(diff, diff, 0.0f);
    }
}

__global__ void reduce_sum_kernel(float* in, float* out, int size) {
    // This kernel performs a parallel reduction using shared memory.
    // It assumes 'size' is a power of 2 for optimal performance.
    extern __shared__ float s_data[];

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    float thread_partial_sum = 0.0f;
    if (idx < size) {
        thread_partial_sum = in[idx];
    }

    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads();

    // Perform parallel reduction in shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out[blockIdx.x] = s_data[0];
    }
}

torch::Tensor mse_loss_hip(torch::Tensor predictions, torch::Tensor targets) {
    auto size = predictions.numel();
    auto sum_sq_diff = torch::empty(size, predictions.options());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    mse_loss_kernel<<<num_blocks, block_size>>>(
        predictions.data_ptr<float>(),
        targets.data_ptr<float>(),
        sum_sq_diff.data_ptr<float>(),
        size
    );

    // Perform reduction to get the total sum of squared differences
    float total_sum_sq_diff;
    auto total_sum_sq_diff_tensor = torch::zeros({1}, predictions.options());
    const int reduction_block_size = 256;
    const int reduction_num_blocks = (size + reduction_block_size - 1) / reduction_block_size;

    // Allocate shared memory for reduction
    size_t shared_mem_bytes = reduction_block_size * sizeof(float);
    reduce_sum_kernel<<<reduction_num_blocks, reduction_block_size, shared_mem_bytes>>>(
        sum_sq_diff.data_ptr<float>(),
        total_sum_sq_diff_tensor.data_ptr<float>(),
        size
    );

    // Copy the result from GPU to CPU
    hipMemcpy(&total_sum_sq_diff, total_sum_sq_diff_tensor.data_ptr<float>(), sizeof(float), hipMemcpyDeviceToHost);

    return torch::tensor(total_sum_sq_diff / size, predictions.options());
}
"""

mse_loss = load_inline(
    name="mse_loss",
    cpp_sources=mse_loss_cpp_source,
    functions=["mse_loss_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mse_loss = mse_loss

    def forward(self, predictions, targets):
        return self.mse_loss.mse_loss_hip(predictions, targets)