import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused Group Normalization and Hardtanh
fused_group_norm_hardtanh_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf, fminf

// Kernel for fused Group Normalization and Hardtanh.
// This kernel assumes NCHW format for the input tensor.
// Each block processes one group for one batch element.
// It calculates mean and variance for that group, normalizes,
// and then applies Hardtanh.
__global__ void fused_group_norm_hardtanh_kernel(
    const float* input,
    float* output,
    float* gamma, // learnable weight
    float* beta,  // learnable bias
    float hardtanh_min,
    float hardtanh_max,
    int N, // batch_size
    int C, // out_features
    int H, // 1 (flattened)
    int W, // 1 (flattened)
    int num_groups,
    int group_size_C) {

    // Each block is responsible for one group within one batch element.
    // gridDim.x = N, gridDim.y = num_groups
    int n_idx = blockIdx.x; // Batch index
    int g_idx = blockIdx.y; // Group index

    if (n_idx < N && g_idx < num_groups) {
        // Calculate the starting channel index for this group
        int start_c_idx = g_idx * group_size_C;

        // Calculate mean for this group
        float mean_sum = 0.0f;
        for (int c_offset = 0; c_offset < group_size_C; ++c_offset) {
            int c_idx = start_c_idx + c_offset;
            mean_sum += input[n_idx * C + c_idx];
        }
        float mean_val = mean_sum / group_size_C;

        // Calculate variance for this group
        float var_sum = 0.0f;
        for (int c_offset = 0; c_offset < group_size_C; ++c_offset) {
            int c_idx = start_c_idx + c_offset;
            float val = input[n_idx * C + c_idx] - mean_val;
            var_sum += val * val;
        }
        float var_val = var_sum / group_size_C;
        float std_val = sqrtf(var_val);

        // Iterate over channels in this group and apply normalization, gamma, beta, and Hardtanh
        for (int c_offset = 0; c_offset < group_size_C; ++c_offset) {
            int c_idx = start_c_idx + c_offset;
            float x_val = input[n_idx * C + c_idx];
            
            // Group Normalization: (x - mean) / sqrt(variance)
            float normalized_val = (x_val - mean_val) / std_val;
            
            // Element-wise scaling and shifting (gamma and beta)
            float scaled_val = normalized_val * gamma[c_idx] + beta[c_idx];
            
            // Hardtanh: max(min_val, min(max_val, x))
            float hardtanh_val = fmaxf(hardtanh_min, fminf(hardtanh_max, scaled_val));
            
            output[n_idx * C + c_idx] = hardtanh_val;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_group_norm_hardtanh_hip(
    torch::Tensor input,
    torch::Tensor gamma,
    torch::Tensor beta,
    float hardtanh_min,
    float hardtanh_max,
    int num_groups) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    // Get dimensions from the input tensor
    // The input tensor is expected to be (N, C, H, W) but H and W are flattened to 1
    int N = input.size(0); // batch_size
    int C = input.size(1); // out_features
    int H = 1;             // flattened
    int W = 1;             // flattened

    // Calculate group_size_C
    int group_size_C = C / num_groups;

    // Create an empty output tensor on the same device and with the same data type as input
    auto output = torch::empty_like(input);

    // Define block and grid dimensions for kernel launch
    // Each block processes one group for one batch element.
    // A common block size for channel operations is 256.
    const int block_size = 256; 
    dim3 block_dim(block_size);
    // gridDim.x = N, gridDim.y = num_groups
    dim3 grid_dim(N, num_groups);

    // Launch the HIP kernel
    fused_group_norm_hardtanh_kernel<<<grid_dim, block_dim>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        hardtanh_min,
        hardtanh_max,
        N,
        C,
        H,
        W,
        num_groups,
        group_size_C
    );

    return output;
}
"""

# Load the fused HIP kernel
fused_group_norm_hardtanh = load_inline(
    name="fused_group_norm_hardtanh",
    cpp_sources=fused_group_norm_hardtanh_cpp_source,
    functions=["fused_group_norm_hardtanh_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM, then a fused Group Normalization and Hardtanh
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_features, out_features, num_groups, hardtanh_min, hardtanh_max):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Initialize learnable parameters for Group Normalization and move them to the GPU
        self.gamma = nn.Parameter(torch.ones(out_features)).cuda()
        self.beta = nn.Parameter(torch.zeros(out_features)).cuda()
        self.num_groups = num_groups
        self.hardtanh_min = hardtanh_min
        self.hardtanh_max = hardtanh_max
        # Store a reference to the fused HIP operation
        self.fused_op = fused_group_norm_hardtanh

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. Perform the linear transformation (GEMM)
        x = self.gemm(x) # Output shape: (batch_size, out_features)

        # 2. Call the fused HIP kernel for Group Normalization and Hardtanh
        # The output of the linear layer (x) is (batch_size, out_features).
        # For Group Normalization, we treat out_features as channels (C),
        # and since it's flattened, H and W are 1.
        # The gamma and beta parameters are (out_features,).
        x = self.fused_op.fused_group_norm_hardtanh_hip(
            x,
            self.gamma,
            self.beta,
            self.hardtanh_min,
            self.hardtanh_max,
            self.num_groups
        )
        
        return x

batch_size = 1024
in_features = 8192
out_features = 8192
num_groups = 16
hardtanh_min = -2.0
hardtanh_max = 2.0

def get_inputs():
    return [torch.rand(batch_size, in_features)]

def get_init_inputs():
    return [in_features, out_features, num_groups, hardtanh_min, hardtanh_max]