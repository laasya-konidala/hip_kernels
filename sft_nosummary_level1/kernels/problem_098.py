import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

kl_div_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For logf, fmaxf

__global__ void kl_div_kernel(const float* predictions, const float* targets, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        float p_val = predictions[idx];
        float t_val = targets[idx];
        
        // KL divergence formula: sum(t * log(t/p)) / N
        // For numerical stability, we handle log(0) and 0*log(0) cases.
        // log(0) is -inf, but 0*log(0) is 0. So, we use fmaxf(p_val, 1e-20f) to avoid log(0).
        float log_term = logf(fmaxf(p_val, 1e-20f));
        out[idx] = t_val * log_term;
    }
}

torch::Tensor kl_div_hip(torch::Tensor predictions, torch::Tensor targets) {
    auto size = predictions.numel();
    auto out = torch::empty(size, predictions.options());

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    kl_div_kernel<<<num_blocks, block_size>>>(predictions.data_ptr<float>(), targets.data_ptr<float>(), out.data_ptr<float>(), size);

    // Sum the results and divide by the total number of elements for 'batchmean' reduction
    float total_kl_div = out.sum().item<float>();
    float batchmean_kl_div = total_kl_div / size;
    
    return torch::full({1}, batchmean_kl_div, predictions.options());
}
"""

kl_div = load_inline(
    name="kl_div",
    cpp_sources=kl_div_cpp_source,
    functions=["kl_div_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.kl_div = kl_div

    def forward(self, predictions, targets):
        # Ensure inputs are on the correct device and type
        predictions = predictions.to(torch.float32).cuda()
        targets = targets.to(torch.float32).cuda()

        # Call the custom HIP kernel for KL divergence
        return self.kl_div.kl_div_hip(predictions, targets)