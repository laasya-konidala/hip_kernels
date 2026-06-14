import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

huber_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fminf, fmaxf

__global__ void huber_loss_kernel(const float* predictions, const float* targets, float* losses, float delta, int size) {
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

torch::Tensor huber_loss_hip(torch::Tensor predictions, torch::Tensor targets, float delta) {
    auto size = predictions.numel();
    auto losses = torch::zeros_like(predictions);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    huber_loss_kernel<<<num_blocks, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), losses.data_ptr<float>(), delta, size);

    return losses;
}
"""

huber_loss = load_inline(
    name="huber_loss",
    cpp_sources=huber_loss_cpp_source,
    functions=["huber_loss_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """A model that computes Smooth L1 (Huber) Loss for regression tasks."""
    def __init__(self):
        super(ModelNew, self).__init__()
        self.huber_loss = huber_loss
        self.delta = 1.0 # Default delta for Huber loss, can be adjusted

    def forward(self, predictions, targets):
        return self.huber_loss.huber_loss_hip(predictions, targets, self.delta).mean()