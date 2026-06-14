import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for element-wise minimum reduction along dimension 1 (columns) for 4D tensors.
# Input tensor shape: (N, C, H, W)
# Output tensor shape: (N, 1, H, W)
min_reduce_dim1_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

// Kernel for element-wise minimum reduction along dimension 1 (columns) for 4D tensors.
// Each thread processes one element in the output tensor.
// It iterates through the C dimension (channels) to find the minimum value.
__global__ void min_reduce_dim1_kernel(const float* input, float* output, int N, int C, int H, int W) {
    // Calculate global index for the output tensor (N, 1, H, W)
    // Flattened index: n * (H * W) + h * W + w
    int idx_out = blockIdx.x * blockDim.x + threadIdx.x;

    // Total elements in the output tensor (N * H * W)
    int total_out_elements = N * H * W;

    if (idx_out < total_out_elements) {
        // Decompose flattened output index to N, H, W coordinates
        int n = idx_out / (H * W);
        int hw_idx = idx_out % (H * W);
        int h = hw_idx / W;
        int w = hw_idx % W;

        // Initialize with the maximum possible float value
        float current_min = FLT_MAX;

        // Iterate through the C dimension (channels) to find the minimum value
        // Input tensor index: n * (C * H * W) + c * (H * W) + h * W + w
        for (int c = 0; c < C; ++c) {
            int idx_in = n * C * H * W + c * H * W + h * W + w;
            float val = input[idx_in];
            if (val < current_min) {
                current_min = val;
            }
        }
        
        // Store the minimum value in the output tensor
        // Output tensor index: n * (1 * H * W) + 0 * (H * W) + h * W + w
        int idx_out_final = n * H * W + h * W + w;
        output[idx_out_final] = current_min;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor min_reduce_dim1_hip(torch::Tensor input) {
    // Ensure input tensor is on the CUDA device and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous().cuda();

    // Get dimensions of the input tensor (N, C, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor on the CUDA device with shape (N, 1, H, W)
    torch::Tensor output = torch::empty({N, 1, H, W}, input.options());

    // Calculate kernel launch parameters
    // Each thread processes one element in the output tensor (N * H * W elements)
    int total_out_elements = N * H * W;
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_out_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    min_reduce_dim1_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),     // Pointer to input data
        output.data_ptr<float>(),    // Pointer to output data
        N, C, H, W                   // Dimensions passed to the kernel
    );

    return output;
}
"""

# Load the custom HIP kernel for element-wise minimum reduction
min_reduce_dim1 = load_inline(
    name="min_reduce_dim1",
    cpp_sources=min_reduce_dim1_cpp_source,
    functions=["min_reduce_dim1_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a GEMM, Group Normalization, Minimum operation, and Bias addition.
    The minimum reduction along dimension 1 is replaced with a custom HIP kernel.
    """
    def __init__(self, in_features, out_features, num_groups, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the CUDA device
        self.gemm = nn.Linear(in_features, out_features).cuda()
        # Initialize GroupNorm and move to CUDA device
        self.group_norm = nn.GroupNorm(num_groups, out_features).cuda()
        # Initialize the bias parameter and move to CUDA device
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        
        # Store a reference to the custom minimum reduction HIP kernel
        self.min_reduce_dim1 = min_reduce_dim1

    def forward(self, x):
        # Ensure the input tensor is on the CUDA device before processing
        if not x.is_cuda:
            x = x.cuda()

        # 1. GEMM (nn.Linear)
        x = self.gemm(x) # Output shape: (batch_size, out_features)

        # 2. Group Normalization
        # The output of GEMM is (batch_size, out_features).
        # GroupNorm expects at least 3 dimensions (N, C, ...).
        # We need to add two dummy dimensions (H=1, W=1) to match (N, C, H, W).
        # This is a common practice for applying 2D normalization layers to flattened data.
        x_groupnorm_input = x.unsqueeze(-1).unsqueeze(-1) # Output shape: (batch_size, out_features, 1, 1)
        x = self.group_norm(x_groupnorm_input) # Output shape: (batch_size, out_features, 1, 1)

        # 3. Minimum reduction along dimension 1 (columns)
        # The output of GroupNorm is (batch_size, out_features, 1, 1).
        # We need to perform a minimum reduction along the out_features dimension (dim=1).
        # The custom HIP kernel expects a 4D tensor and reduces along dimension 1.
        # The PyTorch equivalent would be: x = torch.min(x, dim=1, keepdim=True)[0]
        # Our kernel produces (batch_size, 1, 1, 1), which is correct for broadcasting.
        x = self.min_reduce_dim1.min_reduce_dim1_hip(x) # Output shape: (batch_size, 1, 1, 1)

        # 4. Bias addition
        # The output of the custom min reduction is (batch_size, 1, 1, 1).
        # The bias tensor is (1, out_features, 1, 1).
        # PyTorch broadcasting will handle the addition correctly.
        x = x + self.bias # Output shape: (batch_size, out_features, 1, 1)
        
        return x