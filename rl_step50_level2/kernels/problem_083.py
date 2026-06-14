import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_groupnorm_min_clamp_dropout_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fminf, fmaxf

// Fused kernel for Group Normalization, minimum, and clamp.
// This kernel takes the output of a 3D convolution (N, C, D, H, W),
// applies group normalization, then a minimum value threshold,
// and finally a clamp between a min and max value.
// The group normalization is a simplified version that calculates
// mean and variance over the spatial (D, H, W) dimensions for each group,
// and normalizes the input accordingly.
__global__ void fused_groupnorm_min_clamp_kernel(
    const float* input,
    float* output,
    float* running_mean,
    float* running_var,
    float* gamma, // learnable weight
    float* beta,  // learnable bias
    int N, int C, int D, int H, int W, int groups, float min_value, float max_value, float epsilon) {

    // Each block processes one (N, C) slice.
    // This means each block handles the entire spatial (D, H, W) for one (N, C) pair.
    int nc_idx = blockIdx.x;

    // Calculate N and C indices for the current slice
    int n = nc_idx / C;
    int c = nc_idx % C;

    // Calculate the total number of spatial elements in one (D, H, W) slice
    long long spatial_elements_per_slice = (long long)D * H * W;

    // Calculate the starting index for the current (N, C) slice in the input tensor
    long long input_slice_offset = (long long)n * C * spatial_elements_per_slice + (long long)c * spatial_elements_per_slice;

    // Determine the group index for the current channel 'c'
    int group_idx = c / (C / groups);

    // Calculate mean and variance for the current group over the spatial dimensions (D, H, W)
    // This is a reduction over the spatial_elements_per_slice.
    // For simplicity and to ensure correctness with the block size, we use a single thread for reduction.
    // In a production environment, a more sophisticated reduction strategy (e.g., parallel tree reduction)
    // would be used to handle larger spatial dimensions efficiently.
    if (threadIdx.x == 0) {
        float mean_val = 0.0f;
        float var_val = 0.0f;

        // Iterate over the spatial elements of the current (N, C) slice
        for (long long i = 0; i < spatial_elements_per_slice; ++i) {
            mean_val += input[input_slice_offset + i];
        }
        mean_val /= spatial_elements_per_slice;

        // Calculate variance using the calculated mean
        for (long long i = 0; i < spatial_elements_per_slice; ++i) {
            float val = input[input_slice_offset + i];
            var_val += (val - mean_val) * (val - mean_val);
        }
        var_val /= spatial_elements_per_slice;

        // Store the calculated mean and variance in the running_mean and running_var arrays
        // These arrays have dimensions (groups, C/groups).
        // The index for the current group's mean/variance is simply group_idx.
        running_mean[group_idx] = mean_val;
        running_var[group_idx] = var_val;
    }
    __syncthreads(); // Ensure all blocks have their mean and variance calculated before proceeding

    // Each thread processes multiple elements from the current (N, C) slice.
    // The index 'i' represents the current spatial element being processed.
    for (long long i = threadIdx.x; i < spatial_elements_per_slice; i += blockDim.x) {
        float val = input[input_slice_offset + i];

        // Apply Group Normalization using the pre-calculated mean and variance for the group
        // The gamma and beta parameters are per-channel.
        float normalized_val = gamma[c] * ((val - running_mean[group_idx]) / sqrtf(running_var[group_idx] + epsilon)) + beta[c];

        // Apply the minimum value threshold (element-wise minimum with min_value)
        float min_applied_val = fminf(normalized_val, min_value);

        // Apply the clamp operation (element-wise clamp between min_value and max_value)
        float clamped_val = fmaxf(fminf(min_applied_val, max_value), min_value);

        // Store the final result in the output tensor
        output[input_slice_offset + i] = clamped_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_groupnorm_min_clamp_hip(
    torch::Tensor input,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor gamma,
    torch::Tensor beta,
    int groups,
    float min_value,
    float max_value,
    float epsilon) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    running_mean = running_mean.contiguous();
    running_var = running_var.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    // Get dimensions from the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty_like(input);

    // Each block processes one (N, C) pair. So, the number of blocks is N * C.
    int num_nc_pairs = N * C;
    const int block_size = 256; // A common and generally efficient block size
    int num_blocks = num_nc_pairs; // One block per (N, C) pair

    // Launch the HIP kernel
    // The gridDim is (num_blocks, 1, 1), and the blockDim is (block_size, 1, 1).
    // The kernel expects a 1D block_size for its main loop.
    fused_groupnorm_min_clamp_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        running_mean.data_ptr<float>(),
        running_var.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        N, C, D, H, W, groups, min_value, max_value, epsilon
    );

    return output;
}
"""

fused_groupnorm_min_clamp = load_inline(
    name="fused_groupnorm_min_clamp",
    cpp_sources=conv3d_groupnorm_min_clamp_dropout_cpp_source,
    functions=["fused_groupnorm_min_clamp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, then a fused sequence of
    Group Normalization, minimum, and clamp operations using a custom HIP kernel,
    followed by dropout.
    """
    def __init__(self, in_channels, out_channels, kernel_size, groups, min_value, max_value, dropout_p):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the GPU
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        
        # Initialize Group Normalization parameters and move them to the GPU
        # The running_mean and running_var are (groups, C/groups)
        self.num_groups = groups
        self.group_norm_channels = out_channels
        self.running_mean = nn.Parameter(torch.zeros(groups, out_channels // groups)).cuda()
        self.running_var = nn.Parameter(torch.ones(groups, out_channels // groups)).cuda()
        self.gamma = nn.Parameter(torch.ones(out_channels)).cuda() # learnable weight
        self.beta = nn.Parameter(torch.zeros(out_channels)).cuda() # learnable bias
        
        # Store constants for the fused kernel
        self.min_value = min_value
        self.max_value = max_value
        self.epsilon = 1e-5 # A common epsilon value for Group Normalization
        
        # Initialize the dropout layer and move it to the GPU
        self.dropout = nn.Dropout(dropout_p).cuda()
        
        # Store a reference to the fused HIP operation
        self.fused_groupnorm_min_clamp_op = fused_groupnorm_min_clamp

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation
        x = self.conv(x)

        # Call the fused HIP kernel for Group Normalization, minimum, and clamp
        # The running_mean and running_var are (groups, C/groups), so we pass self.running_mean.data_ptr<float>()
        x = self.fused_groupnorm_min_clamp_op.fused_groupnorm_min_clamp_hip(
            x,
            self.running_mean,
            self.running_var,
            self.gamma,
            self.beta,
            self.num_groups,
            self.min_value,
            self.max_value,
            self.epsilon
        )

        # Apply dropout to the output of the fused operations
        x = self.dropout(x)
        
        return x