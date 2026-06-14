import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

triplet_margin_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf

__global__ void triplet_margin_loss_kernel(
    const float* anchor, const float* positive, const float* negative,
    float* output, float margin, int size) {
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float d_ap = anchor[idx] - positive[idx]; // Distance between anchor and positive
        float d_an = anchor[idx] - negative[idx]; // Distance between anchor and negative
        
        // Triplet Margin Loss formula: max(0, margin + d_ap - d_an)
        output[idx] = fmaxf(0.0f, margin + d_ap - d_an);
    }
}

torch::Tensor triplet_margin_loss_hip(
    torch::Tensor anchor, torch::Tensor positive, torch::Tensor negative, float margin) {
    
    auto size = anchor.numel();
    auto output = torch::empty(size, anchor.options());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    triplet_margin_loss_kernel<<<num_blocks, block_size>>>(
        anchor.data_ptr<float>(), positive.data_ptr<float>(), negative.data_ptr<float>(),
        output.data_ptr<float>(), margin, size);

    // Sum the losses for the batch
    return output.sum();
}
"""

triplet_margin_loss = load_inline(
    name="triplet_margin_loss",
    cpp_sources=triplet_margin_loss_cpp_source,
    functions=["triplet_margin_loss_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, margin=1.0):
        super(ModelNew, self).__init__()
        self.margin = margin
        self.triplet_margin_loss = triplet_margin_loss

    def forward(self, anchor, positive, negative):
        return self.triplet_margin_loss.triplet_margin_loss_hip(anchor, positive, negative, self.margin)