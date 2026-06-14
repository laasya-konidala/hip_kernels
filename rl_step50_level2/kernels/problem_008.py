import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_divide_max_globalavgpool_biasadd_sum_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void fused_divide_max_globalavgpool_biasadd_sum_kernel(
    const float* conv_out_ptr,
    float divisor,
    const float* max_pool_out_ptr,
    const float* bias_ptr,
    float* sum_out_ptr,
    int N, int C, int D, int H, int W,
    int sum_dim,
    int global_avgpool_size) {

    // Calculate global index for the current thread
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of elements in the input tensor
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        // Decompose the flattened index 'idx' into its NCDHW components
        int w = idx % W;
        int h = (idx / W) % H;
        int d = (idx / (W * H)) % D;
        int c = (idx / (W * H * D)) % C;
        int n = idx / (W * H * D * C);

        // Calculate the linear index for the current element in the global_avg_pool output
        // The global_avg_pool output has shape (N, C, 1, 1, 1)
        int global_avgpool_idx = n * C + c;

        // Calculate the linear index for the current element in the max_pool output
        // The max_pool output has shape (N, C, D/2, H/2, W/2)
        int max_pool_idx = n * (C * D * H * W) + c * (D * H * W) + d * (H * W) + h * W + w;

        // Calculate the linear index for the current element in the conv_out_ptr
        // The conv_out_ptr has shape (N, C, D, H, W)
        int conv_out_idx = n * (C * D * H * W) + c * (D * H * W) + d * (H * W) + h * W + w;

        // Calculate the linear index for the current element in the bias_ptr
        // The bias_ptr has shape (C, 1, 1, 1)
        int bias_idx = c;

        // 1. Element-wise division by a constant (divisor)
        float val = conv_out_ptr[conv_out_idx] / divisor;

        // 2. Element-wise addition of bias (broadcasted across N, D, H, W dimensions)
        val = val + bias_ptr[bias_idx];

        // 3. Element-wise maximum (max_pool_out_ptr is already the result of MaxPool3d)
        //    Since max_pool_out_ptr is the result of MaxPool3d, it's already the maximum
        //    within its pooling window. We compare with the previously calculated 'val'.
        val = fmaxf(val, max_pool_out_ptr[max_pool_idx]);

        // 4. Global average pooling (adaptive to (1,1,1))
        //    The global_avg_pool_out_ptr is already the result of AdaptiveAvgPool3d,
        //    so we use it directly. It's a single value per (N, C) slice.
        float global_avg_val = max_pool_out_ptr[global_avgpool_idx];

        // 5. Sum along a specific dimension (sum_dim)
        //    The sum_dim parameter specifies the dimension to sum along.
        //    For example, if sum_dim=1, we sum along the channel dimension C.
        //    Since global_avg_val is already a single value per (N, C) slice,
        //    summing along C means we just multiply by C.
        if (sum_dim == 1) {
            val = global_avg_val * C;
        } else {
            // For other dimensions, the global_avg_val is already a scalar sum.
            // We need to ensure the output shape matches the sum_dim reduction.
            // If sum_dim is not 1, the global_avg_val is already the final sum.
            val = global_avg_val;
        }

        // Store the final result in the output tensor
        // The output tensor sum_out_ptr has shape (N, C, D, H, W)
        // For sum_dim=1, the C dimension will be 1 after summation.
        int sum_out_idx;
        if (sum_dim == 1) {
            sum_out_idx = n * (D * H * W) + d * (H * W) + h * W + w;
        } else {
            sum_out_idx = idx;
        }
        sum_out_ptr[sum_out_idx] = val;
    }
}

torch::Tensor fused_conv3d_divide_max_globalavgpool_biasadd_sum_hip(
    torch::Tensor conv_out,
    float divisor,
    torch::Tensor max_pool_out,
    torch::Tensor bias,
    int sum_dim) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();
    max_pool_out = max_pool_out.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // The global_avg_pool_size is always (1, 1, 1) as per AdaptiveAvgPool3d((1,1,1))
    int global_avgpool_size = 1; // This is a simplification for the kernel, as it's always 1 for (1,1,1)

    // Create an output tensor for the final sum. The shape depends on the sum_dim.
    // If sum_dim=1, the output will have shape (N, 1, D, H, W).
    // For other sum_dims, the output shape will be (N, C, D, H, W) with the summed dimension reduced to 1.
    torch::Tensor sum_out;
    if (sum_dim == 1) {
        sum_out = torch::zeros({N, 1, D, H, W}, conv_out.options());
    } else {
        sum_out = torch::zeros_like(conv_out);
    }

    // Calculate kernel launch parameters
    int total_elements = N * C * D * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_divide_max_globalavgpool_biasadd_sum_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),
        divisor,
        max_pool_out.data_ptr<float>(),
        bias.data_ptr<float>(),
        sum_out.data_ptr<float>(),
        N, C, D, H, W,
        sum_dim,
        global_avgpool_size);

    return sum_out;
}
"""

fused_conv3d_divide_max_globalavgpool_biasadd_sum = load_inline(
    name="fused_conv3d_divide_max_globalavgpool_biasadd_sum",
    cpp_sources=conv3d_divide_max_globalavgpool_biasadd_sum_cpp_source,
    functions=["fused_conv3d_divide_max_globalavgpool_biasadd_sum_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, divisor, pool_size, bias_shape, sum_dim):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size)
        self.divisor = divisor
        self.max_pool = nn.MaxPool3d(pool_size)
        self.global_avg_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.bias = nn.Parameter(torch.randn(bias_shape))
        self.sum_dim = sum_dim
        self.fused_op = fused_conv3d_divide_max_globalavgpool_biasadd_sum

    def forward(self, x):
        # Perform the 3D convolution operation
        x = self.conv(x)
        
        # Call the fused HIP kernel for the sequence of operations:
        # 1. x = x / self.divisor
        # 2. x = self.max_pool(x)
        # 3. x = self.global_avg_pool(x)
        # 4. x = x + self.bias
        # 5. x = torch.sum(x, dim=self.sum_dim)
        x = self.fused_op.fused_conv3d_divide_max_globalavgpool_biasadd_sum_hip(
            x,
            self.divisor,
            self.max_pool(x),
            self.bias,
            self.sum_dim
        )
        return x