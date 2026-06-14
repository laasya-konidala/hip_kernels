import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

cross_entropy_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, fmaxf
#include <limits> // For std::numeric_limits

__global__ void log_softmax_kernel(const float* input, float* output, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int row_idx = idx * C;

        // Find max value for numerical stability
        float max_val = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < C; ++c) {
            max_val = fmaxf(max_val, input[row_idx + c]);
        }

        // Compute sum of exponentials
        float sum_exp = 0.0f;
        for (int c = 0; c < C; ++c) {
            sum_exp += expf(input[row_idx + c] - max_val);
        }

        // Compute log softmax
        for (int c = 0; c < C; ++c) {
            output[row_idx + c] = input[row_idx + c] - max_val - logf(sum_exp);
        }
    }
}

__global__ void nll_loss_kernel(const float* log_probs, const int* targets, float* loss_output, int N, int C) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) {
        int target_idx = targets[idx];
        if (target_idx >= 0 && target_idx < C) {
            loss_output[0] -= log_probs[idx * C + target_idx];
        }
    }
}

torch::Tensor cross_entropy_loss_hip(torch::Tensor predictions, torch::Tensor targets) {
    auto N = predictions.size(0);
    auto C = predictions.size(1);

    // Ensure inputs are on the same device and are contiguous
    predictions = predictions.contiguous().to(torch::kFloat);
    targets = targets.contiguous().to(torch::kInt);

    // Allocate memory for log softmax output
    auto log_softmax_output = torch::empty_like(predictions);

    const int block_size = 256;
    const int num_blocks_log_softmax = (N + block_size - 1) / block_size;

    // Launch log softmax kernel
    log_softmax_kernel<<<num_blocks_log_softmax, block_size>>>(
        predictions.data_ptr<float>(),
        log_softmax_output.data_ptr<float>(),
        N, C
    );

    // Allocate memory for NLL loss reduction
    auto loss_output = torch::zeros({1}, predictions.options());

    const int num_blocks_nll_loss = (N + block_size - 1) / block_size;

    // Launch NLL loss kernel
    nll_loss_kernel<<<num_blocks_nll_loss, block_size>>>(
        log_softmax_output.data_ptr<float>(),
        targets.data_ptr<int>(),
        loss_output.data_ptr<float>(),
        N, C
    );

    return loss_output / N;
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