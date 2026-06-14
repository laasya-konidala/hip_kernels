import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

concatenate_channels_cpp_source = """
#include <hip/hip_runtime.h>

__global__ void concatenate_channels_kernel(
    const float* branch1x1_ptr, int C1,
    const float* branch3x3_ptr, int C2,
    const float* branch5x5_ptr, int C3,
    const float* branch_pool_ptr, int C4,
    float* out_ptr,
    int B, int H, int W, int total_C) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements_out = B * total_C * H * W;

    if (idx < total_elements_out) {
        int w_out = idx % W;
        int h_out = (idx / (W * total_C)) % H;
        int c_out = (idx / (W * H * total_C)) % total_C;
        int b_out = idx / (total_C * H * W);

        int spatial_stride = H * W;

        int c_in_base = c_out % total_C;
        int c_in_channel = c_out / total_C;

        int c_in, C_in;
        const float* branch_ptr;

        if (c_in_channel == 0) {
            c_in = c_in_base;
            C_in = C1;
            branch_ptr = branch1x1_ptr;
        } else if (c_in_channel == 1) {
            c_in = c_in_base;
            C_in = C2;
            branch_ptr = branch3x3_ptr;
        } else if (c_in_channel == 2) {
            c_in = c_in_base;
            C_in = C3;
            branch_ptr = branch5x5_ptr;
        } else { // c_in_channel == 3
            c_in = c_in_base;
            C_in = C4;
            branch_ptr = branch_pool_ptr;
        }

        int in_idx = b_out * C_in * spatial_stride + c_in * spatial_stride + h_out * W + w_out;
        out_ptr[idx] = branch_ptr[in_idx];
    }
}

torch::Tensor concatenate_channels_hip(
    torch::Tensor branch1x1,
    torch::Tensor branch3x3,
    torch::Tensor branch5x5,
    torch::Tensor branch_pool) {

    int B = branch1x1.size(0);
    int C1 = branch1x1.size(1);
    int H = branch1x1.size(2);
    int W = branch1x1.size(3);

    int C2 = branch3x3.size(1);
    int C3 = branch5x5.size(1);
    int C4 = branch_pool.size(1);

    int total_C = C1 + C2 + C3 + C4;

    auto out = torch::zeros({B, total_C, H, W}, branch1x1.options());

    const int block_size = 256;
    const int total_elements = B * total_C * H * W;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    concatenate_channels_kernel<<<num_blocks, block_size>>>(
        branch1x1.data_ptr<float>(), C1,
        branch3x3.data_ptr<float>(), C2,
        branch5x5.data_ptr<float>(), C3,
        branch_pool.data_ptr<float>(), C4,
        out.data_ptr<float>(),
        B, H, W, total_C
    );

    return out;
}
"""

concatenate_channels = load_inline(
    name="concatenate_channels",
    cpp_sources=concatenate_channels_cpp_source,
    functions=["concatenate_channels_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_1x1, reduce_3x3, out_3x3, reduce_5x5, out_5x5, pool_proj):
        super(ModelNew, self).__init__()
        
        # 1x1 convolution branch
        self.branch1x1 = nn.Conv2d(in_channels, out_1x1, kernel_size=1)
        
        # 3x3 convolution branch
        self.branch3x3 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_3x3, kernel_size=1),
            nn.Conv2d(reduce_3x3, out_3x3, kernel_size=3, padding=1)
        )
        
        # 5x5 convolution branch
        self.branch5x5 = nn.Sequential(
            nn.Conv2d(in_channels, reduce_5x5, kernel_size=1),
            nn.Conv2d(reduce_5x5, out_5x5, kernel_size=5, padding=2)
        )
        
        # Max pooling branch
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, pool_proj, kernel_size=1)
        )
        
        self.concatenate_channels = concatenate_channels

    def forward(self, x):
        branch1x1 = self.branch1x1(x)
        branch3x3 = self.branch3x3(x)
        branch5x5 = self.branch5x5(x)
        branch_pool = self.branch_pool(x)
        
        return self.concatenate_channels.concatenate_channels_hip(branch1x1, branch3x3, branch5x5, branch_pool)