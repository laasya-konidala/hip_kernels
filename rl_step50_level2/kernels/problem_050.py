import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_scale_avgpool_biasadd_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose_scale_avgpool_biasadd_scale_kernel(
    const float* input,
    const float* scale1_ptr,
    const float* avgpool_output,
    const float* bias,
    const float* scale2_ptr,
    float* output,
    int N, int C, int D, int H, int W) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * D * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCDHW tensor, the index 'idx' corresponds to:
        // n * (C*D*H*W) + c * (D*H*W) + d * (H*W) + h * W + w
        // So, c = (idx / (D*H*W)) % C;
        int c_idx = (idx / (D * H * W)) % C;

        float val = input[idx];
        
        // Apply first scaling
        val = val * *scale1_ptr;

        // Add avgpool_output (element-wise)
        // The avgpool_output tensor is NCDHW, so its flattened index is the same as 'idx'
        val = val + avgpool_output[idx];

        // Add bias (broadcasted)
        // The bias tensor is C111, so its flattened index is just c_idx
        val = val + bias[c_idx];

        // Apply second scaling
        val = val * *scale2_ptr;

        output[idx] = val;
    }
}

torch::Tensor conv_transpose_scale_avgpool_biasadd_scale_hip(
    torch::Tensor input,
    torch::Tensor scale1,
    torch::Tensor avgpool_output,
    torch::Tensor bias,
    torch::Tensor scale2) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    scale1 = scale1.contiguous();
    avgpool_output = avgpool_output.contiguous();
    bias = bias.contiguous();
    scale2 = scale2.contiguous();

    // Get dimensions of the input tensor (N, C, D, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int D = input.size(2);
    int H = input.size(3);
    int W = input.size(4);

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty_like(input);

    // Calculate kernel launch parameters
    int total_elements = N * C * D * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_scale_avgpool_biasadd_scale_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        scale1.data_ptr<float>(),
        avgpool_output.data_ptr<float>(),
        bias.data_ptr<float>(),
        scale2.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C, D, H, W
    );

    return output;
}
"""

conv_transpose_scale_avgpool_biasadd_scale = load_inline(
    name="conv_transpose_scale_avgpool_biasadd_scale",
    cpp_sources=conv_transpose_scale_avgpool_biasadd_scale_cpp_source,
    functions=["conv_transpose_scale_avgpool_biasadd_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """Model that performs a 3D transposed convolution, scaling, average pooling, bias addition, and scaling.
    Optimized using a custom HIP kernel for the sequence: scaling, avgpool_output addition, bias addition, and scaling.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, scale1, scale2, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize PyTorch layers and parameters, moving them to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        self.scale1 = nn.Parameter(torch.tensor(scale1)).cuda()
        self.avg_pool = nn.AvgPool3d(kernel_size=2).cuda()
        self.bias = nn.Parameter(torch.randn(bias_shape)).cuda()
        self.scale2 = nn.Parameter(torch.tensor(scale2)).cuda()

        # Store a reference to the custom HIP operation
        self.fused_op = conv_transpose_scale_avgpool_biasadd_scale

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # The original model sequence was:
        # x = x * self.scale1
        # x = self.avg_pool(x)
        # x = x + self.bias
        # x = x * self.scale2

        # The custom HIP kernel fuses the last three operations:
        # x = (x * scale1) + avgpool_output + bias) * scale2
        # where avgpool_output is the result of self.avg_pool(x).

        # Perform average pooling
        avgpool_output = self.avg_pool(x)

        # Call the custom HIP kernel for the fused operations:
        # (x * scale1) + avgpool_output + bias) * scale2
        x = self.fused_op.conv_transpose_scale_avgpool_biasadd_scale_hip(x, self.scale1, avgpool_output, self.bias, self.scale2)
        
        return x