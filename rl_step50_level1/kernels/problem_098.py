import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

kl_div_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, logf, fmaxf

__global__ void kl_div_loss_kernel(const float* predictions_log, const float* targets, float* output, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float p = expf(predictions_log[idx]); // Convert log probability back to probability
        float q = targets[idx];
        
        // Ensure q is not zero to avoid division by zero. If q is 0, the KL divergence term is 0.
        // This is a common practice in numerical computations of KL divergence.
        if (q > 0.0f) {
            output[idx] = p * (logf(p) - logf(q));
        } else {
            output[idx] = 0.0f;
        }
    }
}

torch::Tensor kl_div_loss_hip(torch::Tensor predictions, torch::Tensor targets) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    predictions = predictions.contiguous();
    targets = targets.contiguous();

    auto size = predictions.numel();
    auto output = torch::zeros_like(predictions);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    // The input to torch.nn.functional.kl_div is the log of the predictions.
    // So, we pass predictions.log() to the kernel, which then exponentiates it.
    kl_div_loss_kernel<<<num_blocks, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), output.data_ptr<float>(), size);

    // The reduction 'batchmean' in PyTorch's kl_div is equivalent to sum(output) / batch_size.
    // For a 2D tensor (N, M), batch_size is N.
    // We manually perform this reduction here.
    float total_kl_div = 0.0f;
    for (int i = 0; i < size; ++i) {
        total_kl_div += output.data_ptr<float>()[i];
    }
    int batch_size = predictions.size(0);
    float mean_kl_div = total_kl_div / batch_size;

    return torch::full_like(output, mean_kl_div);
}
"""

kl_div_loss = load_inline(
    name="kl_div_loss",
    cpp_sources=kl_div_loss_cpp_source,
    functions=["kl_div_loss_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that computes Kullback-Leibler Divergence for comparing two distributions
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self):
        super(ModelNew, self).__init__()
        self.kl_div_loss = kl_div_loss

    def forward(self, predictions, targets):
        return self.kl_div_loss.kl_div_loss_hip(predictions, targets)