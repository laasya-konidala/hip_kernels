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
// Output: assignment (B x N x K) tensor.
// `clusters` is the total number of clusters (K+G).
// `ghost_clusters` is the number of ghost clusters to remove (G).
__global__ void fused_softmax_ghost_kernel(const float* assignment_in, float* assignment_out,
                                           int B, int N, int clusters, int ghost_clusters) {
    // Each block processes one (B, N) slice (i.e., one row of the 3D tensor).
    int bn_idx = blockIdx.x; // Global index for B*N pairs
    
    // Calculate B and N indices for the current slice
    int b = bn_idx / N;
    int n = bn_idx % N;

    // Offset to the start of the current (B, N) slice in the input tensor (B x N x (K+G))
    long long offset_in = (long long)b * N * clusters + (long long)n * clusters;

    // Offset to the start of the current (B, N) slice in the output tensor (B x N x K)
    long long offset_out = (long long)b * N * (clusters - ghost_clusters) + (long long)n * (clusters - ghost_clusters);

    // Shared memory for block-wide reduction (sum of exponentials for softmax denominator)
    // The size of this array (s_data) is passed via the third argument to the kernel launch (shared_mem_bytes).
    extern __shared__ float s_data[];

    // --- Softmax Calculation ---
    // Step 1: Compute the maximum value for numerical stability
    // Initialize with the smallest possible float value
    float thread_max_val = -FLT_MAX;
    for (int k = threadIdx.x; k < clusters; k += blockDim.x) {
        thread_max_val = fmaxf(thread_max_val, assignment_in[offset_in + k]);
    }

    // Use shared memory for reduction to find the maximum value for the entire block
    s_data[threadIdx.x] = thread_max_val;
    __syncthreads(); // Ensure all partial maxes are written to shared memory

    // Perform parallel reduction in shared memory to find the maximum value for the slice
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] = fmaxf(s_data[threadIdx.x], s_data[threadIdx.x + s]);
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float max_val = s_data[0]; // The maximum value for the slice (available to all threads)

    // Step 2: Compute the sum of exponentials for the denominator of the softmax
    float thread_sum_exp = 0.0f;
    for (int k = threadIdx.x; k < clusters; k += blockDim.x) {
        thread_sum_exp += expf(assignment_in[offset_in + k] - max_val);
    }

    // Use shared memory for reduction to sum the exponentials for the entire block
    s_data[threadIdx.x] = thread_sum_exp;
    __syncthreads(); // Ensure all partial sums are written to shared memory

    // Perform parallel reduction in shared memory to get the total sum of exponentials
    // This reduction assumes blockDim.x is a power of 2.
    for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
        if (threadIdx.x < s) {
            s_data[threadIdx.x] += s_data[threadIdx.x + s];
        }
        __syncthreads(); // Synchronize after each step of reduction
    }

    float sum_exp = s_data[0]; // The sum of exponentials for the slice (available to all threads)

    // Step 3: Compute the softmax and store the result, excluding the ghost clusters
    for (int k = threadIdx.x; k < clusters - ghost_clusters; k += blockDim.x) {
        float numerator = expf(assignment_in[offset_in + k] - max_val);
        assignment_out[offset_out + k] = numerator / sum_exp;
    }
}

// PyTorch wrapper for fused_softmax_ghost_kernel
torch::Tensor fused_softmax_ghost_hip(torch::Tensor assignment_in, int ghost_clusters) {
    // Input validation
    TORCH_CHECK(assignment_in.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(assignment_in.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(assignment_in.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(assignment_in.dim() == 3, "Input tensor must be 3-dimensional (B, N, K+G)");
    TORCH_CHECK(ghost_clusters > 0, "ghost_clusters must be greater than 0");
    TORCH_CHECK(assignment_in.size(2) > ghost_clusters, "Input clusters (K+G) must be greater than ghost_clusters (G)");

    // Get dimensions of the input tensor
    int B = assignment_in.size(0);
    int N = assignment_in.size(1);
    int clusters = assignment_in.size(2); // K + G
    int K = clusters - ghost_clusters;    // K

    // Create an empty output tensor on the GPU with the same options (dtype, device) as the input
    // The output shape is (B, N, K)
    torch::Tensor assignment_out = torch::empty({B, N, K}, assignment_in.options());

    // Each block processes one (B, N) pair. So, the number of blocks is B * N.
    int num_bn_pairs = B * N; 
    const int block_size = 256; // A common and generally efficient block size (power of 2 for reduction)
    int num_blocks = num_bn_pairs;

    // Calculate shared memory size required for the reduction arrays
    // We need `block_size` floats for the reduction.
    size_t shared_mem_bytes = block_size * sizeof(float);

    // Launch the HIP kernel
    // The shared_mem_bytes argument is crucial for dynamic shared memory.
    fused_softmax_ghost_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        assignment_in.data_ptr<float>(),     // Pointer to input data (B x N x (K+G))
        assignment_out.data_ptr<float>(),    // Pointer to output data (B x N x K)
        B, N, clusters, ghost_clusters       // Dimensions passed to the kernel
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

class ModelNew(nn.Module):
    def __init__(self, cluster_size, feature_size, ghost_clusters):
        super(ModelNew, self).__init__()
        
        self.feature_size = feature_size
        self.cluster_size = cluster_size
        self.ghost_clusters = ghost_clusters
        self.total_clusters = cluster_size + ghost_clusters
        
        # Initialize the cluster weights (D x (K+G))
        init_sc = (1 / math.sqrt(feature_size))
        self.clusters = nn.Parameter(init_sc * torch.randn(feature_size, self.total_clusters))
        
        # Initialize BatchNorm1d for the assignment scores (K+G)
        self.batch_norm = nn.BatchNorm1d(self.total_clusters)
        
        # Initialize the visual word clusters (1 x D x K)
        self.clusters2 = nn.Parameter(init_sc * torch.randn(1, feature_size, cluster_size))
        
        # Output dimension is cluster_size * feature_size
        self.out_dim = self.cluster_size * feature_size
        
        # Store the fused HIP kernel for later use
        self.fused_softmax_ghost_op = fused_softmax_ghost

    def forward(self, x, mask=None):
        # Input validation
        if x.device != self.clusters.device:
            raise ValueError(f"x.device {x.device} != cluster.device {self.clusters.device}")
        
        # Get the maximum number of features (N) across the batch
        max_sample = x.size(1)
        
        # Reshape the input tensor from (B, N, D) to (BN, D)
        x = x.view(-1, self.feature_size)
        
        # Calculate the assignment scores (BN x (K+G)) using a matrix multiplication
        # This corresponds to the `th.matmul(x, self.clusters)` line in the original code.
        assignment = torch.matmul(x, self.clusters)
        
        # Apply Batch Normalization to the assignment scores
        assignment = self.batch_norm(assignment)
        
        # Call the fused HIP kernel for softmax and ghost cluster removal
        # This replaces the following lines:
        # assignment = F.softmax(assignment, dim=1)  # BN x (K+G) -> BN x (K+G)
        # assignment = assignment[:, :self.cluster_size]  # BN x (K+G) -> BN x K
        assignment = self.fused_softmax_ghost_op.fused_softmax_ghost_hip(assignment, self.ghost_clusters)
        
        # Reshape the assignment tensor from (BN x K) to (B x N x K)
        assignment = assignment.view(-1, max_sample, self.cluster_size)
        
        # Calculate the sum of assignments for each cluster (B x 1 x K)
        a_sum = torch.sum(assignment, dim=1, keepdim=True)
        
        # Calculate the `a` tensor (B x D x K) using broadcasting
        a = a_sum * self.clusters2
        
        # Transpose the assignment tensor for the subsequent matmul (B x K x N)
        assignment = assignment.transpose(1, 2)
        
        # Reshape the input features tensor from (BN x D) to (B x N x D)
        x = x.view(-1, max_sample, self.feature_size)
        
        # Calculate the VLAD (B x K x D) using a matrix multiplication
        # This corresponds to the `th.matmul(assignment, x)` line in the original code.
        vlad = torch.matmul(assignment, x)
        
        # Transpose the VLAD tensor to (B x D x K)
        vlad = vlad.transpose(1, 2)
        
        # Subtract the `a` tensor from the VLAD tensor (element-wise)
        vlad = vlad - a
        
        # L2 intra norm along dimension 2 (columns, i.e., K)
        vlad = F.normalize(vlad, p=2, dim=2)
        
        # Flatten the VLAD tensor from (B x D x K) to (B x DK)
        vlad = vlad.reshape(-1, self.cluster_size * self.feature_size)
        
        # L2 norm along dimension 1 (rows, i.e., B)
        vlad = F.normalize(vlad, p=2, dim=1)
        
        return vlad  # B x DK