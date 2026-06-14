import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

fire_module_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For fmaxf

__global__ void relu_kernel(const float* in, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = fmaxf(0.0f, in[idx]);
    }
}

__global__ void cat_kernel(const float* expand1x1_in, const float* expand3x3_in, float* out,
                           int B, int H, int W, int C1, int C2) {
    int b_idx = blockIdx.z;
    int h_idx = blockIdx.y;
    int w_idx = blockIdx.x;

    if (b_idx < B && h_idx < H && w_idx < W) {
        int base_idx_out = b_idx * H * W * (C1 + C2) + h_idx * W * (C1 + C2) + w_idx * (C1 + C2);

        for (int c1_idx = 0; c1_idx < C1; ++c1_idx) {
            int idx_in_expand1x1 = b_idx * H * W * C1 + h_idx * W * C1 + w_idx * C1 + c1_idx;
            int idx_out = base_idx_out + c1_idx;
            out[idx_out] = expand1x1_in[idx_in_expand1x1];
        }

        for (int c2_idx = 0; c2_idx < C2; ++c2_idx) {
            int idx_in_expand3x3 = b_idx * H * W * C2 + h_idx * W * C2 + w_idx * C2 + c2_idx;
            int idx_out = base_idx_out + C1 + c2_idx;
            out[idx_out] = expand3x3_in[idx_in_expand3x3];
        }
    }
}

torch::Tensor relu_hip(torch::Tensor input) {
    auto size = input.numel();
    auto out = torch::empty_like(input);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    relu_kernel<<<num_blocks, block_size>>>(input.data_ptr<float>(), out.data_ptr<float>(), size);
    return out;
}

torch::Tensor cat_hip(torch::Tensor expand1x1_out, torch::Tensor expand3x3_out) {
    TORCH_CHECK(expand1x1_out.is_cuda(), "expand1x1_out must be on GPU");
    TORCH_CHECK(expand3x3_out.is_cuda(), "expand3x3_out must be on GPU");
    TORCH_CHECK(expand1x1_out.is_floating_point(), "expand1x1_out must be a floating-point tensor");
    TORCH_CHECK(expand3x3_out.is_floating_point(), "expand3x3_out must be a floating-point tensor");
    TORCH_CHECK(expand1x1_out.dtype() == torch::kFloat32, "expand1x1_out must be float32");
    TORCH_CHECK(expand3x3_out.dtype() == torch::kFloat32, "expand3x3_out must be float32");

    TORCH_CHECK(expand1x1_out.dim() == 4, "expand1x1_out must be a 4D tensor (N, C, H, W)");
    TORCH_CHECK(expand3x3_out.dim() == 4, "expand3x3_out must be a 4D tensor (N, C, H, W)");

    TORCH_CHECK(expand1x1_out.size(0) == expand3x3_out.size(0), "Batch sizes must match");
    TORCH_CHECK(expand1x1_out.size(2) == expand3x3_out.size(2), "Heights must match");
    TORCH_CHECK(expand1x1_out.size(3) == expand3x3_out.size(3), "Widths must match");

    int B = expand1x1_out.size(0);
    int H = expand1x1_out.size(2);
    int W = expand1x1_out.size(3);
    int C1 = expand1x1_out.size(1);
    int C2 = expand3x3_out.size(1);

    auto out = torch::empty({B, C1 + C2, H, W}, expand1x1_out.options());

    const int block_size_x = 16; // Threads per block in X dimension
    const int block_size_y = 16; // Threads per block in Y dimension
    const int block_size_z = 1;  // Threads per block in Z dimension

    dim3 block_dim(block_size_x, block_size_y, block_size_z);
    dim3 grid_dim(W / block_size_x + (W % block_size_x != 0),
                  H / block_size_y + (H % block_size_y != 0),
                  B);

    cat_kernel<<<grid_dim, block_dim>>>(
        expand1x1_out.data_ptr<float>(),
        expand3x3_out.data_ptr<float>(),
        out.data_ptr<float>(),
        B, H, W, C1, C2
    );

    return out;
}
"""

fire_module = load_inline(
    name="fire_module",
    cpp_sources=fire_module_cpp_source,
    functions=["relu_hip", "cat_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, squeeze_channels, expand1x1_channels, expand3x3_channels):
        super(ModelNew, self).__init__()
        
        self.squeeze = nn.Conv2d(in_channels, squeeze_channels, kernel_size=1).cuda()
        self.expand1x1 = nn.Conv2d(squeeze_channels, expand1x1_channels, kernel_size=1).cuda()
        self.expand3x3 = nn.Conv2d(squeeze_channels, expand3x3_channels, kernel_size=3, padding=1).cuda()

        self.relu_hip = fire_module.relu_hip
        self.cat_hip = fire_module.cat_hip

    def forward(self, x):
        x = self.squeeze(x)
        x = self.relu_hip(x)
        
        expand1x1_out = self.expand1x1(x)
        expand1x1_out = self.relu_hip(expand1x1_out)
        
        expand3x3_out = self.expand3x3(x)
        expand3x3_out = self.relu_hip(expand3x3_out)
        
        return self.cat_hip(expand1x1_out, expand3x3_out)