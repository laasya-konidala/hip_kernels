import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

group_norm_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For sqrtf

// Kernel for calculating mean and variance for each group
// Each block processes one group.
__global__ void group_norm_mean_var_kernel(
    const float* x_ptr,
    float* mean_out_ptr,
    float* var_out_ptr,
    int N, // batch_size
    int C, // num_features
    int H, // dim1
    int W, // dim2
    int G  // num_groups
) {
    int group_idx = blockIdx.x;

    if (group_idx < G) {
        int CpG = C / G; // Channels per group
        int c_start = group_idx * CpG;

        float mean_val = 0.0f;
        float var_val = 0.0f;
        long long total_elements_in_group = (long long)N * H * W * CpG;

        // Each thread calculates a partial sum for mean and variance.
        // This uses a grid-stride loop to ensure all elements are processed.
        for (long long idx = threadIdx.x + blockIdx.y * blockDim.x; idx < total_elements_in_group; idx += gridDim.y * blockDim.x) {
            // Map idx to (n, c, h, w) coordinates
            // idx = n * (CpG * H * W) + c * (H * W) + h * W + w
            long long temp_idx = idx;
            int w = temp_idx % W;
            temp_idx /= W;
            int h = temp_idx % H;
            temp_idx /= H;
            int c_offset = temp_idx % CpG;
            int c = c_start + c_offset;
            temp_idx /= CpG;
            int n = temp_idx;

            float val = x_ptr[(long long)n * C * H * W + (long long)c * H * W + (long long)h * W + w];
            mean_val += val;
            var_val += val * val;
        }

        // Use shared memory for reduction within the block.
        // The size of this shared memory array is passed via the kernel launch configuration.
        extern __shared__ float s_data[];
        s_data[threadIdx.x] = mean_val;
        s_data[threadIdx.x + blockDim.x] = var_val;
        __syncthreads();

        // Perform parallel reduction in shared memory to get the total sum for mean and variance.
        // This reduction assumes blockDim.x is a power of 2.
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_data[threadIdx.x] += s_data[threadIdx.x + s];
                s_data[threadIdx.x + blockDim.x] += s_data[threadIdx.x + s + blockDim.x];
            }
            __syncthreads();
        }

        // Only the first thread in the block writes the final mean and variance for the group.
        if (threadIdx.x == 0) {
            mean_out_ptr[group_idx] = s_data[0] / total_elements_in_group;
            var_out_ptr[group_idx] = s_data[blockDim.x] / total_elements_in_group - mean_out_ptr[group_idx] * mean_out_ptr[group_idx];
        }
    }
}

// Kernel for applying normalization and affine transformation for each group.
// Each block processes one group.
__global__ void group_norm_normalize_kernel(
    const float* x_ptr,
    const float* mean_in_ptr,
    const float* var_in_ptr,
    const float* gamma_ptr, // learnable weight
    const float* beta_ptr,   // learnable bias
    float* out_ptr,
    int N, // batch_size
    int C, // num_features
    int H, // dim1
    int W, // dim2
    int G  // num_groups
) {
    int group_idx = blockIdx.x;

    if (group_idx < G) {
        int CpG = C / G; // Channels per group
        int c_start = group_idx * CpG;

        float epsilon = 1e-5f; // A small constant for numerical stability

        // Each thread processes elements from one group.
        // This uses a grid-stride loop to ensure all elements are processed.
        for (long long idx = threadIdx.x + blockIdx.y * blockDim.x; idx < (long long)N * H * W * CpG; idx += gridDim.y * blockDim.x) {
            // Map idx to (n, c, h, w) coordinates
            // idx = n * (CpG * H * W) + c * (H * W) + h * W + w
            long long temp_idx = idx;
            int w = temp_idx % W;
            temp_idx /= W;
            int h = temp_idx % H;
            temp_idx /= H;
            int c_offset = temp_idx % CpG;
            int c = c_start + c_offset;
            temp_idx /= CpG;
            int n = temp_idx;

            float val = x_ptr[(long long)n * C * H * W + (long long)c * H * W + (long long)h * W + w];
            float mean_val = mean_in_ptr[group_idx];
            float var_val = var_in_ptr[group_idx];

            // Calculate normalized value
            float normalized_val = (val - mean_val) / sqrtf(var_val + epsilon);

            // Apply affine transformation
            out_ptr[(long long)n * C * H * W + (long long)c * H * W + (long long)h * W + w] = gamma_ptr[c] * normalized_val + beta_ptr[c];
        }
    }
}

// Python binding for the mean and variance kernel
torch::Tensor group_norm_mean_var_hip(torch::Tensor x, int G) {
    // Ensure input tensor is on the CUDA device and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    x = x.contiguous();

    // Get dimensions from the input tensor
    int N = x.size(0); // batch_size
    int C = x.size(1); // num_features
    int H = x.size(2); // dim1
    int W = x.size(3); // dim2

    // Output tensors for mean and variance, shape (G,)
    auto mean_out = torch::zeros(G, x.options());
    auto var_out = torch::zeros(G, x.options());

    // Each block processes one group. So, num_blocks_x = G.
    int num_blocks_x = G;
    const int block_size = 256; // A common block size for parallel reduction
    // The y-dimension of the grid is used for grid-stride looping within each block.
    // It needs to be large enough to cover all elements in one group.
    long long total_elements_per_group = (long long)N * H * W * C / G;
    int num_blocks_y = (total_elements_per_group + block_size - 1) / block_size;

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be 2 * block_size * sizeof(float)
    size_t shared_mem_bytes = 2 * block_size * sizeof(float);

    // Launch the kernel
    // The grid is (num_blocks_x, num_blocks_y)
    // The block size is (block_size, 1, 1)
    // The shared memory size is passed via the last argument to the kernel launch
    group_norm_mean_var_kernel<<<dim3(num_blocks_x, num_blocks_y), dim3(block_size, 1, 1), shared_mem_bytes>>>(
        x.data_ptr<float>(),
        mean_out.data_ptr<float>(),
        var_out.data_ptr<float>(),
        N, C, H, W, G
    );

    return std::make_tuple(mean_out, var_out);
}

// Python binding for the normalization kernel
torch::Tensor group_norm_normalize_hip(
    torch::Tensor x,
    torch::Tensor mean_in,
    torch::Tensor var_in,
    torch::Tensor gamma,
    torch::Tensor beta,
    int G
) {
    // Ensure input tensors are on the CUDA device and are contiguous
    x = x.contiguous();
    mean_in = mean_in.contiguous();
    var_in = var_in.contiguous();
    gamma = gamma.contiguous();
    beta = beta.contiguous();

    // Get dimensions from the input tensor
    int N = x.size(0); // batch_size
    int C = x.size(1); // num_features
    int H = x.size(2); // dim1
    int W = x.size(3); // dim2

    // Output tensor, same shape as input
    auto out = torch::zeros_like(x);

    // Each block processes one group. So, num_blocks_x = G.
    int num_blocks_x = G;
    const int block_size = 256; // A common block size for parallel processing
    // The y-dimension of the grid is used for grid-stride looping within each block.
    // It needs to be large enough to cover all elements in one group.
    long long total_elements_per_group = (long long)N * H * W * C / G;
    int num_blocks_y = (total_elements_per_group + block_size - 1) / block_size;

    // Launch the kernel
    // The grid is (num_blocks_x, num_blocks_y)
    // The block size is (block_size, 1, 1)
    group_norm_normalize_kernel<<<dim3(num_blocks_x, num_blocks_y), dim3(block_size, 1, 1)>>>(
        x.data_ptr<float>(),
        mean_in.data_ptr<float>(),
        var_in.data_ptr<float>(),
        gamma.data_ptr<float>(),
        beta.data_ptr<float>(),
        out.data_ptr<float>(),
        N, C, H, W, G
    );

    return out;
}
"""

group_norm_custom = load_inline(
    name="group_norm_custom",
    cpp_sources=group_norm_cpp_source,
    functions=["group_norm_mean_var_hip", "group_norm_normalize_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_features: int, num_groups: int):
        super(ModelNew, self).__init__()
        self.num_features = num_features
        self.num_groups = num_groups
        # Initialize learnable parameters gamma and beta
        # These are typically learned during training
        self.gamma = nn.Parameter(torch.ones(num_features))
        self.beta = nn.Parameter(torch.zeros(num_features))
        # Store the custom group normalization functions
        self.group_norm_mean_var = group_norm_custom.group_norm_mean_var_hip
        self.group_norm_normalize = group_norm_custom.group_norm_normalize_hip

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the CUDA device
        if not x.is_cuda:
            x = x.cuda()

        # Get dimensions from the input tensor
        N, C, H, W = x.size()

        # Call the custom HIP kernel for calculating mean and variance
        mean_out, var_out = self.group_norm_mean_var(x, self.num_groups)

        # Call the custom HIP kernel for normalization and affine transformation
        out = self.group_norm_normalize(x, mean_out, var_out, self.gamma, self.beta, self.num_groups)
        
        return out

batch_size = 112  # scaled up
features = 64
num_groups = 8
dim1 = 512
dim2 = 512

def get_inputs():
    x = torch.rand(batch_size, features, dim1, dim2)
    return [x]

def get_init_inputs():
    return [features, num_groups] # num_features