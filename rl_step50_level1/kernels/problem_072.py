import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv_transpose3d_kernel(
    const float* input,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C_in, int D_in, int H_in, int W_in,
    int C_out, int D_out, int H_out, int W_out,
    int K_d, int K_h, int K_w,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int G) {

    // Calculate global index for the current output element
    int w_out = blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = blockIdx.y * blockDim.y + threadIdx.y;
    int d_out = blockIdx.z * blockDim.z + threadIdx.z;
    int c_out = blockIdx.w * blockDim.w + threadIdx.w;
    int n = blockIdx.u * blockDim.u + threadIdx.u;

    // Check bounds for output dimensions
    if (n < N && c_out < C_out && d_out < D_out && h_out < H_out && w_out < W_out) {
        float sum = 0.0f;
        // Calculate input spatial coordinates (d_in, h_in, w_in) corresponding to (d_out, h_out, w_out)
        // For transposed convolution, the input coordinate is calculated as:
        // input_coord = output_coord * stride - padding
        int d_in = d_out * S_d - P_d;
        int h_in = h_out * S_h - P_h;
        int w_in = w_out * S_w - P_w;

        // Determine the group index for the current output channel
        int g_out = c_out / (C_out / G);

        // Iterate over input channels (C_in) within the current group
        for (int c_in = g_out * (C_in / G); c_in < (g_out + 1) * (C_in / G); ++c_in) {
            // Iterate over kernel dimensions (K_d, K_h, K_w)
            for (int k_d = 0; k_d < K_d; ++k_d) {
                for (int k_h = 0; k_h < K_h; ++k_h) {
                    for (int k_w = 0; k_w < K_w; ++k_w) {
                        // Calculate input spatial coordinates for the current kernel element
                        int current_d_in = d_in + k_d;
                        int current_h_in = h_in + k_h;
                        int current_w_in = w_in + k_w;

                        // Check bounds for input dimensions
                        if (current_d_in >= 0 && current_d_in < D_in &&
                            current_h_in >= 0 && current_h_in < H_in &&
                            current_w_in >= 0 && current_w_in < W_in) {
                            // Calculate flattened indices for input, weight, and output
                            // Input: NCDHW
                            int input_idx = n * (C_in * D_in * H_in * W_in) +
                                            c_in * (D_in * H_in * W_in) +
                                            current_d_in * (H_in * W_in) +
                                            current_h_in * W_in +
                                            current_w_in;

                            // Weight: C_outC_inDHW
                            int weight_idx = c_out * (C_in * K_d * K_h * K_w) +
                                             c_in * (K_d * K_h * K_w) +
                                             k_d * (K_h * K_w) +
                                             k_h * K_w +
                                             k_w;
                            // Perform element-wise multiplication and accumulate
                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
            }
        }
        // Store the accumulated sum in the output tensor
        // Output: NCDHW
        int output_idx = n * (C_out * D_out * H_out * W_out) +
                         c_out * (D_out * H_out * W_out) +
                         d_out * (H_out * W_out) +
                         h_out * W_out +
                         w_out;
        output[output_idx] = sum;

        // Add bias if provided
        if (bias != nullptr) {
            // Bias: C_out
            output[output_idx] += bias[c_out];
        }
    }
}

torch::Tensor conv_transpose3d_hip(
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor bias,
    int D_out, int H_out, int W_out,
    int S_d, int S_h, int S_w,
    int P_d, int P_h, int P_w,
    int G) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();
    if (bias.defined()) {
        bias = bias.contiguous();
    }

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    int C_out = weight.size(0);
    int K_d = weight.size(2);
    int K_h = weight.size(3);
    int K_w = weight.size(4);

    // Create the output tensor with the specified dimensions and options (dtype, device) as the input
    auto output = torch::zeros({N, C_out, D_out, H_out, W_out}, input.options());

    // Define block and grid dimensions for kernel launch
    // Using a 5D block (w, h, d, c, n) for a more fine-grained parallelization
    dim3 block_size(4, 4, 4, 4, 4); // Example block size, can be tuned for performance
    // Calculate grid dimensions to cover all elements of the output tensor
    dim3 grid_size(
        (W_out + block_size.x - 1) / block_size.x, // w
        (H_out + block_size.y - 1) / block_size.y, // h
        (D_out + block_size.z - 1) / block_size.z, // d
        (C_out + block_size.w - 1) / block_size.w, // c
        (N + block_size.u - 1) / block_size.u      // n
    );

    // Launch the HIP kernel
    conv_transpose3d_kernel<<<grid_size, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        bias.defined() ? bias.data_ptr<float>() : nullptr,
        output.data_ptr<float>(),
        N, C_in, D_in, H_in, W_in,
        C_out, D_out, H_out, W_out,
        K_d, K_h, K_w,
        S_d, S_h, S_w,
        P_d, P_h, P_w,
        G
    );

    return output;
}
"""

conv_transpose3d = load_inline(
    name="conv_transpose3d",
    cpp_sources=conv_transpose3d_cpp_source,
    functions=["conv_transpose3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: tuple = (1, 1, 1), padding: tuple = (0, 0, 0), output_padding: tuple = (0, 0, 0), groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Store the original parameters for the custom kernel
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.output_padding = output_padding
        self.groups = groups
        self.bias = bias

        # Create the weight tensor and move it to the GPU
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, *kernel_size))
        if bias:
            self.bias_param = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias_param = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Get the input dimensions
        N, C_in, D_in, H_in, W_in = x.size()

        # Calculate output dimensions based on the transposed convolution formula
        # L_out = (L_in - 1) * stride - 2 * padding + kernel_size + output_padding
        D_out = (D_in - 1) * self.stride[0] - 2 * self.padding[0] + self.kernel_size[0] + self.output_padding[0]
        H_out = (H_in - 1) * self.stride[1] - 2 * self.padding[1] + self.kernel_size[1] + self.output_padding[1]
        W_out = (W_in - 1) * self.stride[2] - 2 * self.padding[2] + self.kernel_size[2] + self.output_padding[2]

        # Call the custom HIP kernel
        return conv_transpose3d.conv_transpose3d_hip(
            x,
            self.weight,
            self.bias_param,
            D_out, H_out, W_out,
            self.stride[0], self.stride[1], self.stride[2],
            self.padding[0], self.padding[1], self.padding[2],
            self.groups
        )