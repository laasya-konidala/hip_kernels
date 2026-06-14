import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

cross_entropy_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, logf, fmaxf

// Kernel for computing softmax along dimension 1 (num_classes)
// Input: predictions (batch_size, num_classes)
// Output: softmax_output (batch_size, num_classes)
__global__ void softmax_kernel(const float* predictions, float* softmax_output, int batch_size, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        // Find the maximum value for numerical stability
        float max_val = predictions[idx * num_classes];
        for (int j = 1; j < num_classes; ++j) {
            max_val = fmaxf(max_val, predictions[idx * num_classes + j]);
        }

        // Compute the sum of exponentials for the denominator
        float sum_exp = 0.0f;
        for (int j = 0; j < num_classes; ++j) {
            sum_exp += expf(predictions[idx * num_classes + j] - max_val);
        }

        // Compute softmax and store
        for (int j = 0; j < num_classes; ++j) {
            softmax_output[idx * num_classes + j] = expf(predictions[idx * num_classes + j] - max_val) / sum_exp;
        }
    }
}

// Kernel for computing cross entropy loss
// Input: softmax_output (batch_size, num_classes), targets (batch_size)
// Output: loss (scalar)
__global__ void cross_entropy_loss_kernel(const float* softmax_output, const int* targets, float* loss, int batch_size, int num_classes) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        int target_idx = targets[idx];
        float prob = softmax_output[idx * num_classes + target_idx];
        // Use a small epsilon to avoid log(0) which results in -inf
        const float epsilon = 1e-7f;
        float log_prob = logf(fmaxf(prob, epsilon));
        atomicAdd(loss, -log_prob);
    }
}

// Wrapper function to be called from PyTorch
torch::Tensor cross_entropy_loss_hip(torch::Tensor predictions, torch::Tensor targets) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in kernels
    predictions = predictions.contiguous();
    targets = targets.contiguous();

    // Get dimensions
    int batch_size = predictions.size(0);
    int num_classes = predictions.size(1);

    // Allocate output tensor for softmax
    auto softmax_output = torch::zeros_like(predictions);

    // Allocate output tensor for loss (scalar)
    auto loss = torch::zeros(1, predictions.options());

    // Launch softmax kernel
    const int block_size_softmax = 256;
    const int num_blocks_softmax = (batch_size + block_size_softmax - 1) / block_size_softmax;
    softmax_kernel<<<num_blocks_softmax, block_size_softmax>>>(
        predictions.data_ptr<float>(),
        softmax_output.data_ptr<float>(),
        batch_size,
        num_classes
    );

    // Launch cross entropy loss kernel
    const int block_size_loss = 256;
    const int num_blocks_loss = (batch_size + block_size_loss - 1) / block_size_loss;
    cross_entropy_loss_kernel<<<num_blocks_loss, block_size_loss>>>(
        softmax_output.data_ptr<float>(),
        targets.data_ptr<int>(),
        loss.data_ptr<float>(),
        batch_size,
        num_classes
    );

    // Normalize loss by batch size (PyTorch's cross_entropy typically averages over the batch)
    *loss.data_ptr<float>() /= batch_size;

    return loss;
}
"""

cross_entropy_loss = load_inline(
    name="cross_entropy_loss",
    cpp_sources=cross_entropy_loss_cpp_source,
    functions=["cross_entropy_loss_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.cross_entropy_loss = cross_entropy_loss

    def forward(self, predictions, targets):
        return self.cross_entropy_loss.cross_entropy_loss_hip(predictions, targets)