import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_softmax_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For expf, fmaxf

__global__ void conv3d_softmax_kernel(const float* input, float* output,
                                     int N, int C, int D, int H, int W) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        // Calculate the spatial index (d, h, w) from the flattened index
        int w = idx % W;
        int h = (idx / W) % H;
        int d = (idx / (W * H)) % D;
        int c = (idx / (W * H * D)) % C;
        int n = idx / (W * H * D * C);

        // Strides for the input tensor (NCDHW format)
        long long stride_W = 1;
        long long stride_H = W;
        long long stride_D = H * W;
        long long stride_C = D * H * W;
        long long stride_N = C * D * H * W;

        // Shared memory for reduction (sum_exp)
        extern __shared__ float s_sum_exp[];

        float thread_max_val = -INFINITY;
        // Find the maximum value for numerical stability
        for (int cc = 0; cc < C; ++cc) {
            long long input_idx = n * stride_N + cc * stride_C + d * stride_D + h * stride_H + w * stride_W;
            thread_max_val = fmaxf(thread_max_val, input[input_idx]);
        }

        float thread_sum_exp = 0.0f;
        // Compute sum of exponentials
        for (int cc = 0; cc < C; ++cc) {
            long long input_idx = n * stride_N + cc * stride_C + d * stride_D + h * stride_H + w * stride_W;
            thread_sum_exp += expf(input[input_idx] - thread_max_val);
        }

        s_sum_exp[threadIdx.x] = thread_sum_exp;
        __syncthreads();

        // Perform parallel reduction in shared memory to get total sum_exp
        for (unsigned int s = blockDim.x / 2; s > 0; s /= 2) {
            if (threadIdx.x < s) {
                s_sum_exp[threadIdx.x] += s_sum_exp[threadIdx.x + s];
            }
            __syncthreads();
        }

        // Only the first thread writes the final result
        if (threadIdx.x == 0) {
            float total_sum_exp = s_sum_exp[0];
            s_sum_exp[0] = total_sum_exp; // Store the final sum_exp for all threads to access
        }
        __syncthreads();

        // Read the final sum_exp from shared memory
        float total_sum_exp = s_sum_exp[0];

        // Compute softmax values
        for (int cc = 0; cc < C; ++cc) {
            long long input_idx = n * stride_N + cc * stride_C + d * stride_D + h * stride_H + w * stride_W;
            long long output_idx = n * stride_N + cc * stride_C + d * stride_D + h * stride_H + w * stride_W;
            output[output_idx] = expf(input[input_idx] - thread_max_val) / total_sum_exp;
        }
    }
}

torch::Tensor conv3d_softmax_hip(torch::Tensor input) {
    // Ensure input is on CUDA device and is float
    TORCH_CHECK(input.is_cuda(), "Input tensor must be on CUDA device.");
    TORCH_CHECK(input.is_floating_point(), "Input tensor must be a floating-point type.");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "Input tensor must be float32.");

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the same device as input
    auto output = torch::empty_like(input);

    const int block_size = 256; // A common block size, adjust for optimal performance
    const int total_elements = N * C * D * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Dynamically allocated shared memory size for reduction
    size_t shared_mem_bytes = block_size * sizeof(float);

    conv3d_softmax_kernel<<<num_blocks, block_size, shared_mem_bytes>>>(
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

conv3d_softmax = load_inline(
    name="conv3d_softmax",
    cpp_sources=conv3d_softmax_cpp_source,
    functions=["conv3d_softmax_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, pool_kernel_size):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size).cuda()
        self.pool1 = nn.MaxPool3d(pool_kernel_size)
        self.pool2 = nn.MaxPool3d(pool_kernel_size)
        self.conv3d_softmax = conv3d_softmax

    def forward(self, x):
        x = self.conv(x)
        x = self.conv3d_softmax.conv3d_softmax_hip(x)
        x = self.pool1(x)
        x = self.pool2(x)
        return x