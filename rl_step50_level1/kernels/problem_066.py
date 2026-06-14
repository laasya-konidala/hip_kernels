import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_asymmetric_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv3d_asymmetric_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups) {

    // Calculate global index for the current output element
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;
    int c_out = blockIdx.w * blockDim.w + threadIdx.w;

    // Check bounds for output dimensions
    if (w_out < W_out && h_out < H_out && d_out < D_out && c_out < C_out) {
        // Calculate input slice start indices for the current output element
        int w_start = w_out * stride_w - padding_w;
        int h_start = h_out * stride_h - padding_h;
        int d_start = d_out * stride_d - padding_d;

        // Initialize sum for the current output element
        float sum = 0.0f;

        // Iterate over the kernel dimensions
        for (int kd = 0; kd < kernel_size_d; ++kd) {
            for (int kh = 0; kh < kernel_size_h; ++kh) {
                for (int kw = 0; kw < kernel_size_w; ++kw) {
                    // Calculate input slice indices for the current kernel element
                    int w_in = w_start + kw * dilation_w;
                    int h_in = h_start + kh * dilation_h;
                    int d_in = d_start + kd * dilation_d;

                    // Check bounds for input dimensions
                    if (w_in >= 0 && w_in < W_in && h_in >= 0 && h_in < H_in && d_in >= 0 && d_in < D_in) {
                        // Calculate flattened indices for input and weight tensors
                        int input_idx = d_in * (C_in * H_in * W_in) + c_out * (H_in * W_in) + h_in * W_in + w_in;
                        int weight_idx = kd * (C_in * kernel_size_h * kernel_size_w) + kh * (C_in * kernel_size_w) + kw * C_in + c_out;

                        // Accumulate the product
                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
        // Store the result in the output tensor
        int output_idx = d_out * (C_out * H_out * W_out) + c_out * (H_out * W_out) + h_out * W_out + w_out;
        output[output_idx] = sum;
    }
}

torch::Tensor conv3d_asymmetric_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int kernel_size_d, int kernel_size_h, int kernel_size_w,
    int stride_d, int stride_h, int stride_w,
    int padding_d, int padding_h, int padding_w,
    int dilation_d, int dilation_h, int dilation_w,
    int groups) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int kernel_size_d_weight = weight.size(2);
    int kernel_size_h_weight = weight.size(3);
    int kernel_size_w_weight = weight.size(4);

    // Check for dimension mismatches
    TORCH_CHECK(kernel_size_d == kernel_size_d_weight, "Kernel depth mismatch");
    TORCH_CHECK(kernel_size_h == kernel_size_h_weight, "Kernel height mismatch");
    TORCH_CHECK(kernel_size_w == kernel_size_w_weight, "Kernel width mismatch");

    // Calculate output dimensions based on the given formulas
    int D_out = (D_in + 2 * padding_d - dilation_d * (kernel_size_d - 1) - 1) / stride_d + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (kernel_size_h - 1) - 1) / stride_h + 1;
    int W_out = (W_in + 2 * padding_w - dilation_w * (kernel_size_w - 1) - 1) / stride_w + 1;

    // Create the output tensor on the same device and with the same data type as input
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    // Using a 4D block (w, h, d, c) for efficient parallelization
    dim3 block_size(4, 4, 4, 4); // Example block size, can be tuned for performance
    dim3 grid_size(
        (W_out + block_size.x - 1) / block_size.x,
        (H_out + block_size.y - 1) / block_size.y,
        (D_out + block_size.z - 1) / block_size.z,
        (C_out + block_size.w - 1) / block_size.w
    );

    // Launch the HIP kernel
    conv3d_asymmetric_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        kernel_size_d, kernel_size_h, kernel_size_w,
        stride_d, stride_h, stride_w,
        padding_d, padding_h, padding_w,
        dilation_d, dilation_h, dilation_w,
        groups
    );

    return output;
}
"""

conv3d_asymmetric = load_inline(
    name="conv3d_asymmetric",
    cpp_sources=conv3d_asymmetric_kernel_source,
    functions=["conv3d_asymmetric_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), dilation: tuple = (1, 1, 1), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the custom kernel
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, kernel_size[0], kernel_size[1], kernel_size[2]))
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.conv3d_asymmetric = conv3d_asymmetric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the 3D convolution
        return self.conv3d_asymmetric.conv3d_asymmetric_hip(
            x,
            self.weight,
            self.kernel_size[0], self.kernel_size[1], self.kernel_size[2],
            self.stride[0], self.stride[1], self.stride[2],
            self.padding[0], self.padding[1], self.padding[2],
            self.dilation[0], self.dilation[1], self.dilation[2],
            self.groups
        )