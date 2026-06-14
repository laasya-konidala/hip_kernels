import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel for fused softmax and ghost cluster removal
fused_softmax_ghost_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, fmaxf

// Fused kernel for softmax along dimension 1 (columns) and then removing the last `ghost_clusters` columns.
// Input: assignment (B x N x (K+G)) tensor.
// Output: assignment_out (B x N x K) tensor.
// `K` is `cluster_size`, `G` is `ghost_clusters`.
__global__ void fused_softmax_ghost_kernel(const float* assignment_in, float* assignment_out,
                                           int B, int N, int K, int G) {
    // Each block processes one (B, N) slice (i.e., one row of the 3D tensor).
    int bn_idx = blockIdx.x; // Global index for B*N pairs
    
    // Calculate B and N indices for the current slice
    int b = bn_idx / N;
    int n = bn_idx % N;

    // Offset for the current (B, N) slice in the input tensor (B x N x (K+G))
    long long offset_in = (long long)b * N * (K + G) + (long long)n * (K + G);

    // Offset for the current (B, N) slice in the output tensor (B x N x K)
    long long offset_out = (long long)b * N * K + (long long)n * K;

    // Shared memory for block-wide reduction (sum of exponentials for softmax denominator)
    // The size of this array (s_data) is passed via the third argument to the kernel launch (blockDim.x).
    extern __shared__ float s_data[];

    // --- Softmax Calculation ---
    // Step 1: Compute the maximum value for numerical stability
    // Initialize with the smallest possible float value
    float thread_max_val = -FLT_MAX;
    for (int k = threadIdx.x; k < K + G; k += blockDim.x) {
        thread_max_val = fmaxf(thread_max_val, assignment_in[offset_in + k]);
    }

    // Use shared memory for reduction to find the maximum value for the entire row.
    // This reduction assumes blockDim.x is a power of 2.
    s_data[threadIdx.x] = thread_max_val;
    __syncthreads(); // Ensure all partial maxes are written to shared memory

    // Perform parallel reduction in shared memory to find the maximum for the row.
    // This reduction loop assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float max_val = s_data[0]; // The maximum value for the row is now in s_data[0]

    // Step 2: Compute the sum of exponentials (denominator for softmax)
    float thread_sum_exp = 0.0f;
    for (int k = threadIdx.x; k < K + G; k += blockDim.x) {
        thread_sum_exp += expf(assignment_in[offset_in + k] - max_val);
    }

    // Use shared memory for reduction to get the total sum of exponentials for the row.
    s_data[threadIdx.x] = thread_sum_exp;
    __syncthreads(); // Ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory to get the total sum of exponentials.
    // This reduction loop assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float sum_exp = s_data[0]; // The total sum of exponentials is now in s_data[0]

    // Step 3: Compute softmax and store the first K values (excluding ghosts)
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float current_val = assignment_in[offset_in + k];
        assignment_out[offset_out + k] = expf(current_val - max_val) / sum_exp;
    }
}

// PyTorch wrapper for fused_softmax_ghost_kernel
torch::Tensor fused_softmax_ghost_hip(torch::Tensor assignment_in, int K, int G) {
    // Input validation
    TORCH_CHECK(assignment_in.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(assignment_in.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(assignment_in.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(assignment_in.dim() == 3, "Input tensor must be 3-dimensional (B, N, K+G)");
    TORCH_CHECK(K > 0, "cluster_size (K) must be greater than 0");
    TORCH_CHECK(G >= 0, "ghost_clusters (G) must be non-negative");
    TORCH_CHECK(assignment_in.size(2) == K + G, "Input tensor's last dimension (K+G) must match cluster_size + ghost_clusters");

    // Get dimensions of the input tensor
    int B = assignment_in.size(0);
    int N = assignment_in.size(1);

    // Create an empty output tensor on the GPU with shape (B, N, K)
    torch::Tensor assignment_out = torch::empty({B, N, K}, assignment_in.options());

    // Each block processes one (B, N) pair. So, num_blocks = B * N.
    int num_bn_pairs = B * N; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    int num_blocks = num_bn_pairs; 

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    fused_softmax_ghost_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        assignment_in.data_ptr<float>(),     // Pointer to input data (B x N x (K+G))
        assignment_out.data_ptr<float>(),    // Pointer to output data (B x N x K)
        B, N, K, G                           // Dimensions passed to the kernel
    );

    return assignment_out;
}
"""

# Load the fused HIP kernel for softmax and ghost cluster removal
fused_softmax_ghost = load_inline(
    name="fused_softmax_ghost",
    cpp_sources=fused_softmax_ghost_cpp_source,
    functions=["fused_softmax_ghost_hip"],
    verbose=True,
)

# Define the HIP kernel for fused L2 normalization along dimension 2 (columns)
# This kernel normalizes each (B, N) slice (row) independently.
fused_l2_normalize_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for L2 normalization along dimension 2 (columns).
// Input: vlad (B x D x K) tensor.
// Output: vlad_out (B x D x K) tensor.
__global__ void fused_l2_normalize_kernel(const float* vlad_in, float* vlad_out,
                                           int B, int D, int K) {
    // Each block processes one (B, D) slice (i.e., one row of the 3D tensor).
    int bd_idx = blockIdx.x; // Global index for B*D pairs
    
    // Calculate B and D indices for the current slice
    int b = bd_idx / D;
    int d = bd_idx % D;

    // Offset for the current (B, D) slice in the input tensor (B x D x K)
    long long offset_in = (long long)b * D * K + (long long)d * K;

    // Offset for the current (B, D) slice in the output tensor (B x D x K)
    long long offset_out = (long long)b * D * K + (long long)d * K;

    // Shared memory for block-wide reduction (sum of squares for L2 norm)
    // The size of this array (s_data) is passed via the third argument to the kernel launch (blockDim.x).
    extern __shared__ float s_data[];

    // --- L2 Normalization Calculation ---
    // Step 1: Compute the sum of squares for the current (B, D) slice
    float thread_sum_sq = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        float val = vlad_in[offset_in + k];
        thread_sum_sq += val * val;
    }

    // Use shared memory for reduction to get the total sum of squares for the slice.
    s_data[threadIdx.x] = thread_sum_sq;
    __syncthreads(); // Ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory to get the total sum of squares.
    // This reduction loop assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float sum_sq = s_data[0]; // The total sum of squares is now in s_data[0]
    float norm_factor = sqrtf(sum_sq); // Calculate the normalization factor (L2 norm)

    // Step 2: Normalize the current (B, D) slice by the calculated norm_factor
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        vlad_out[offset_out + k] = vlad_in[offset_in + k] / norm_factor;
    }
}

// PyTorch wrapper for fused_l2_normalize_kernel
torch::Tensor fused_l2_normalize_hip(torch::Tensor vlad_in) {
    // Input validation
    TORCH_CHECK(vlad_in.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(vlad_in.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(vlad_in.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(vlad_in.dim() == 3, "Input tensor must be 3-dimensional (B, D, K)");

    // Get dimensions of the input tensor
    int B = vlad_in.size(0);
    int D = vlad_in.size(1);
    int K = vlad_in.size(2);

    // Create an empty output tensor on the GPU with the same shape and options as the input
    torch::Tensor vlad_out = torch::empty_like(vlad_in);

    // Each block processes one (B, D) pair. So, num_blocks = B * D.
    int num_bd_pairs = B * D; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    int num_blocks = num_bd_pairs; 

    // Dynamically allocated shared memory size per block for the reduction array
    // It needs to be block_size * sizeof(float)
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    fused_l2_normalize_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        vlad_in.data_ptr<float>(),     // Pointer to input data (B x D x K)
        vlad_out.data_ptr<float>(),    // Pointer to output data (B x D x K)
        B, D, K                        // Dimensions passed to the kernel
    );

    return vlad_out;
}
"""

# Load the fused HIP kernel for L2 normalization
fused_l2_normalize = load_inline(
    name="fused_l2_normalize",
    cpp_sources=fused_l2_normalize_cpp_source,
    functions=["fused_l2_normalize_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, cluster_size, feature_size, ghost_clusters):
        super().__init__()
        
        self.feature_size = feature_size
        self.cluster_size = cluster_size
        self.ghost_clusters = ghost_clusters
        self.total_clusters = cluster_size + ghost_clusters

        # Initialize the cluster weights (D x (K+G))
        init_sc = (1 / math.sqrt(feature_size))
        self.clusters = nn.Parameter(init_sc * torch.randn(feature_size, self.total_clusters))
        self.batch_norm = nn.BatchNorm1d(self.total_clusters)
        
        # Initialize the visual word weights (1 x D x K)
        self.clusters2 = nn.Parameter(init_sc * torch.randn(1, feature_size, cluster_size))
        
        # Store the output dimension (cluster_size * feature_size)
        self.out_dim = self.cluster_size * feature_size
        
        # Store references to the fused HIP operations
        self.fused_softmax_ghost_op = fused_softmax_ghost
        self.fused_l2_normalize_op = fused_l2_normalize

    def forward(self, x, mask=None):
        # Input validation
        if x.device != self.clusters.device:
            raise ValueError(f"x.device {x.device} != cluster.device {self.clusters.device}")

        # Reshape the input tensor from (B, N, D) to (BN, D)
        B, N, D = x.size()
        x_flat = x.view(-1, D)  # BN x D

        # Calculate the assignment scores (