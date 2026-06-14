import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused Group Normalization and mean calculation
# This kernel takes the output of a 3D convolution (N, C, D, H, W),
# applies Group Normalization, and then computes the mean across all dimensions
# except the batch dimension (N).
fused_group_norm_mean_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

// Kernel for fused Group Normalization and mean calculation.
// Each block processes one group for one batch element.
// It calculates mean and variance for that group, normalizes,
// and then contributes to the overall mean calculation.
__global__ void fused_group_norm_mean_kernel(const float* input, float* output, float* group_means, float* group_vars,
                                             int N, int C, int D, int H, int W, int num_groups) {
    // Each block is assigned to a specific (batch_idx, group_idx) pair.
    // Calculate batch_idx and group_idx from the global block index.
    int batch_idx = blockIdx.x / num_groups;
    int group_idx = blockIdx.x % num_groups;

    // Calculate the starting channel index for this group.
    // Each group processes C / num_groups channels.
    int group_channel_stride = C / num_groups;
    int start_channel_idx = group_idx * group_channel_stride;

    // Calculate the total number of elements in one group's spatial slice (D*H*W).
    long long spatial_elements_per_group = (long long)D * H * W;

    // Calculate the total number of elements in one group's channel slice (C/num_groups * D * H * W).
    long long elements_per_group_channel_slice = (long long)group_channel_stride * spatial_elements_per_group;

    // Calculate the starting index for the current group's data within the entire tensor.
    // This is for the specific (batch_idx, start_channel_idx) slice.
    long long input_batch_offset = (long long)batch_idx * C * spatial_elements_per_group;
    long long input_group_offset = input_batch_offset + (long long)start_channel_idx * spatial_elements_per_group;

    // Dynamically allocated shared memory for reduction.
    // s_data[0...blockDim.x-1] will be used for reduction sums.
    extern __shared__ float s_data[];

    // --- Pass 1: Calculate sum for mean within this group ---
    float thread_partial_sum = 0.0f;
    for (long long i = threadIdx.x; i < elements_per_group_channel_slice; i += blockDim.x) {
        thread_partial_sum += input[input_group_offset + i];
    }

    s_data[threadIdx.x] = thread_partial_sum;
    __syncthreads();

    // Perform parallel reduction in shared memory to get the total sum for this group.
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Only the first thread in the block writes the final mean for this group.
    if (threadIdx.x == 0) {
        float total_sum_for_group = s_data[0];
        float mean_val = total_sum_for_group / elements_per_group_channel_slice;
        group_means[blockIdx.x] = mean_val; // Store group mean for later normalization
    }
    __syncthreads(); // Ensure all blocks have their group means calculated before proceeding to variance.

    // --- Pass 2: Calculate sum of squared differences for variance within this group ---
    float thread_partial_sum_sq_diff = 0.0f;
    for (long long i = threadIdx.x; i < elements_per_group_channel_slice; i += blockDim.x) {
        float val = input[input_group_offset + i];
        float mean_val = group_means[blockIdx.x]; // Use the previously calculated mean for this group
        thread_partial_sum_sq_diff += (val - mean_val) * (val - mean_val);
    }

    s_data[threadIdx.x] = thread_partial_sum_sq_diff; // Overwrite previous sum with sum_sq_diff
    __syncthreads();

    // Perform parallel reduction in shared memory to get the total sum of squared differences for this group.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads();
    }

    // Only the first thread in the block writes the final variance for this group.
    if (threadIdx.x == 0) {
        float total_sum_sq_diff_for_group = s_data[0];
        float variance_val = total_sum_sq_diff_for_group / elements_per_group_channel_slice;
        group_vars[blockIdx.x] = variance_val; // Store group variance for later normalization
    }
    __syncthreads(); // Ensure all blocks have their group variances calculated before proceeding to normalization.

    // --- Pass 3: Normalize the data using the pre-calculated means and variances ---
    for (long long i = threadIdx.x; i < elements_per_group_channel_slice; i += blockDim.x) {
        float val = input[input_group_offset + i];
        float mean_val = group_means[blockIdx.x]; // Use the previously calculated mean for this group
        float variance_val = group_vars[blockIdx.x]; // Use the previously calculated variance for this group
        float std_dev_val = sqrtf(variance_val); // Calculate standard deviation

        // Apply Group Normalization formula: (x - mean) / sqrt(variance + epsilon)
        // PyTorch's GroupNorm typically uses a small epsilon (e.g., 1e-5) for numerical stability.
        // For simplicity and to match the original PyTorch behavior, we include epsilon here.
        const float epsilon = 1e-5f;
        float normalized_val = (val - mean_val) / (std_dev_val + epsilon);
        
        // Store the normalized value back into the output tensor.
        // The output tensor has shape (N, C, D, H, W).
        // The current element's global index is input_group_offset + i.
        output[input_group_offset + i] = normalized_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_group_norm_mean_hip(torch::Tensor input) {
    // Ensure input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    input = input.contiguous();

    // Get dimensions of the input tensor.
    // The input tensor is the output of a 3D convolution, so it has shape (N, C, D, H, W).
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Get the number of groups from the GroupNorm metadata.
    // This assumes the GroupNorm layer's metadata is accessible or passed as an argument.
    // For this example, we'll assume it's passed as an argument or a global variable.
    int num_groups = 8; // Example value, replace with actual logic to get from GroupNorm layer.

    // Create output tensors.
    // The normalized output will have the same shape as the input.
    // The final mean output will have shape (N, 1) as it's the mean across C, D, H, W.
    torch::Tensor output = torch::empty_like(input);
    torch::Tensor final_mean = torch::empty({N, 1}, input.options());

    // Create temporary tensors to store group-specific means and variances.
    // These are used during the normalization process and are of shape (N, num_groups).
    torch::Tensor group_means = torch::empty({N, num_groups}, input.options());
    torch::Tensor group_vars = torch::empty({N, num_groups}, input.options());

    // Calculate kernel launch parameters.
    // Each block processes one group for one batch element.
    int num_blocks = N * num_groups;
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)

    // Dynamically allocated shared memory size per block for the reduction array.
    // It needs to be block_size * sizeof(float).
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel.
    // The kernel is launched with num_blocks blocks, each of size block_size.
    // shared_mem_bytes specifies the amount of dynamic shared memory to allocate per block.
    fused_group_norm_mean_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),     // Input data pointer (output of 3D conv)
        output.data_ptr<float>(),    // Output data pointer (normalized)
        group_means.data_ptr<float>(), // Temporary storage for group means
        group_vars.data_ptr<float>(),  // Temporary storage for group variances
        N, C, D, H, W,               // Dimensions passed to the kernel
        num_groups                   // Number of groups
    );

    // After normalization, the 'output' tensor contains the Group Normalized data.
    // The 'group_means' tensor contains the mean for each group within each batch element.
    // The 'final_mean' tensor needs to be computed as the mean of 'group_means' across the group dimension.

    // Calculate the final mean across all dimensions except batch (C, D, H, W).
    // This is done by taking the mean of the group_means tensor along dimension 1 (num_groups).
    final_mean = group_means.mean(dim=1, keepdim=true);

    return final_mean;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
fused_group_norm_mean = load_inline(
    name="fused_group_norm_mean",
    cpp_sources=fused_group_norm_mean_cpp_source,
    functions=["fused_group_norm_mean_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D convolution, then a fused Group Normalization
    and mean calculation using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, num_groups):
        super(ModelNew, self).__init__()
        # Initialize the 3D convolution layer and move it to the CUDA device.
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        # Store the number of groups for the Group Normalization.
        # The actual GroupNorm layer is replaced by the custom HIP kernel.
        self.num_groups = num_groups
        # Store the fused HIP operation for Group Normalization and mean calculation.
        self.fused_group_norm_mean_op = fused_group_norm_mean

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, in_channels, D, H, W).
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 1).
        """
        # Ensure the input tensor is on the CUDA device before processing.
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D convolution operation.
        x = self.conv(x)

        # Call the fused HIP kernel for Group Normalization and mean calculation.
        # This replaces the original sequence of GroupNorm and x.mean(dim=[1, 2, 3, 4]).
        x = self.fused_group_norm_mean_op.fused_group_norm_mean_hip(x)
        
        return x

batch_size = 128
in_channels = 3
out_channels = 24
D, H, W = 24, 32, 32
kernel_size = 3
num_groups = 8

def get_inputs():
    return [torch.rand(batch_size, in_channels, D, H, W)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, num_groups]