import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

triplet_margin_loss_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For fmaxf, fminf

__global__ void triplet_margin_loss_kernel(
    const float* anchor,
    const float* positive,
    const float* negative,
    float* output,
    float margin,
    int batch_size,
    int dim,
    float* d_pos_dist,
    float* d_neg_dist,
    float* d_max_margin,
    float* d_sum_max_margin
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < batch_size) {
        // Calculate pairwise distances for the current batch item
        // L2 distance: sqrt(sum((anchor - positive)^2))
        float pos_dist = 0.0f;
        float neg_dist = 0.0f;
        for (int j = 0; j < dim; ++j) {
            float diff_pos = anchor[idx * dim + j] - positive[idx * dim + j];
            float diff_neg = anchor[idx * dim + j] - negative[idx * dim + j];
            pos_dist += diff_pos * diff_pos;
            neg_dist += diff_neg * diff_neg;
        }
        pos_dist = sqrtf(pos_dist);
        neg_dist = sqrtf(neg_dist);

        // Store distances for potential backpropagation
        d_pos_dist[idx] = pos_dist;
        d_neg_dist[idx] = neg_dist;

        // Triplet Margin Loss: max(0, margin + pos_dist - neg_dist)
        float max_margin = fmaxf(0.0f, margin + pos_dist - neg_dist);
        
        // Store max_margin for potential backpropagation
        d_max_margin[idx] = max_margin;

        // Accumulate sum of max_margin for the final loss
        atomicAdd(d_sum_max_margin, max_margin);
    }
}

torch::Tensor triplet_margin_loss_hip(
    torch::Tensor anchor,
    torch::Tensor positive,
    torch::Tensor negative,
    float margin
) {
    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    anchor = anchor.contiguous();
    positive = positive.contiguous();
    negative = negative.contiguous();

    // Get dimensions
    int batch_size = anchor.size(0);
    int dim = anchor.size(1);

    // Create output tensor (will be a scalar for the total loss)
    auto output = torch::zeros(1, anchor.options());

    // Create temporary tensors for intermediate results
    // These will be used for potential backpropagation
    auto pos_dist = torch::zeros(batch_size, anchor.options());
    auto neg_dist = torch::zeros(batch_size, anchor.options());
    auto max_margin = torch::zeros(batch_size, anchor.options());
    auto sum_max_margin = torch::zeros(1, anchor.options());

    const int block_size = 256;
    const int num_blocks = (batch_size + block_size - 1) / block_size;

    // Launch the HIP kernel
    triplet_margin_loss_kernel<<<num_blocks, block_size>>>(
        anchor.data_ptr<float>(),
        positive.data_ptr<float>(),
        negative.data_ptr<float>(),
        output.data_ptr<float>(),
        margin,
        batch_size,
        dim,
        pos_dist.data_ptr<float>(),
        neg_dist.data_ptr<float>(),
        max_margin.data_ptr<float>(),
        sum_max_margin.data_ptr<float>()
    );

    // The final loss is the average of max_margin over the batch
    // sum_max_margin is a scalar tensor, so we access its element directly
    output[0] = sum_max_margin[0] / batch_size;

    return output;
}
"""

triplet_margin_loss = load_inline(
    name="triplet_margin_loss",
    cpp_sources=triplet_margin_loss_cpp_source,
    functions=["triplet_margin_loss_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """A model that computes Triplet Margin Loss for metric learning tasks using a custom HIP kernel."""
    def __init__(self, margin=1.0):
        super(ModelNew, self).__init__()
        self.margin = margin
        self.triplet_margin_loss = triplet_margin_loss

    def forward(self, anchor, positive, negative):
        return self.triplet_margin_loss.triplet_margin_loss_hip(anchor, positive, negative, self.margin)