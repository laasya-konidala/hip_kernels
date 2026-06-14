import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

mse_loss_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void mse_loss_kernel(const float* predictions, const float* targets, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float diff = predictions[idx] - targets[idx];
        out[idx] = diff * diff;
    }
}

__global__ void mean_kernel(const float* input, float* out, int size) {
    extern __shared__ float s_data[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        s_data[threadIdx.x] = input[idx];
    } else {
        s_data[threadIdx.x] = 0.0f;
    }
    __syncthreads();

    // Perform parallel reduction using shared memory
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        out[0] = s_data[0] / size;
    }
}

torch::Tensor mse_loss_hip(torch::Tensor predictions, torch::Tensor targets) {
    auto size = predictions.numel();
    auto out = torch::zeros_like(predictions);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    mse_loss_kernel<<<num_blocks, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), out.data_ptr<float>(), size);

    // Calculate mean using a separate kernel for reduction
    float* mean_out_ptr = (float*)malloc(sizeof(float));
    mean_kernel<<<1, block_size, block_size * sizeof(float)>>>(out.data_ptr<float>(), mean_out_ptr, size);
    float mean_value = mean_out_ptr[0];
    free(mean_out_ptr);

    return torch::tensor(mean_value, out.options());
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

batch_size = 32768
input_shape = (32768,)
dim = 1

def get_inputs():
    scale = torch.rand(())
    return [torch.rand(batch_size, *input_shape)*scale, torch.rand(batch_size, *input_shape)]

def get_init_inputs():
    return []