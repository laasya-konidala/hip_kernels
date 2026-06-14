import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv3d_asymmetric_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void conv3d_asymmetric_kernel(
    const float* input,
    const float* weight,
    float* output,
    int N, int C_in, int H_in, int W_in, int D_in,
    int C_out, int K, int S, int P, int D,
    int G, int B) {

    // Calculate global index for the current output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S * D_in;

    if (idx < total_output_elements) {
        // Decompose idx into N, C_out, H_out, W_out, D_out coordinates
        int d_out = idx % D_in;
        int w_out = (idx / D_in) % (W_in - K + 2 * P) / S;
        int h_out = (idx / (D_in * (W_in - K + 2 * P) / S)) % (H_in - K + 2 * P) / S;
        int c_out = (idx / (D_in * (W_in - K + 2 * P) / S * (H_in - K + 2 * P) / S)) % C_out;
        int n = idx / (C_out * D_in * (W_in - K + 2 * P) / S * (H_in - K + 2 * P) / S);

        float sum = 0.0f;
        // Calculate input padding
        int pad_h = P;
        int pad_w = P;

        // Iterate over the kernel depth (K)
        for (int k_d = 0; k_d < K; ++k_d) {
            int d_in = d_out * S + k_d * D - P;

            // Iterate over the kernel height (K)
            for (int k_h = 0; k_h < K; ++k_h) {
                int h_in = h_out * S + k_h - pad_h;

                // Iterate over the kernel width (K)
                for (int k_w = 0; k_w < K; ++k_w) {
                    int w_in = w_out * S + k_w - pad_w;

                    // Check bounds for input
                    if (d_in >= 0 && d_in < D_in && h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                        // Calculate input index
                        int input_idx = n * (C_in * H_in * W_in * D_in) +
                                        c_out * (H_in * W_in * D_in) / G +
                                        h_in * (W_in * D_in) +
                                        w_in * D_in +
                                        d_in;

                        // Calculate weight index
                        int weight_idx = c_out * (C_in / G * K * K * K) +
                                         (c_out / G) * (C_in / G * K * K * K) +
                                         k_h * (C_in / G * K * K) +
                                         k_w * (C_in / G * K) +
                                         k_d * (C_in / G) +
                                         c_out % (C_in / G);

                        sum += input[input_idx] * weight[weight_idx];
                    }
                }
            }
        }
        // Calculate output index
        int output_idx = n * (C_out * (H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S * D_in) +
                         c_out * ((H_in - K + 2 * P) / S * (W_in - K + 2 * P) / S * D_in) +
                         h_out * ((W_in - K + 2 * P) / S * D_in) +
                         w_out * D_in +
                         d_out;

        output[output_idx] = sum;
    }
}

torch::Tensor conv3d_asymmetric_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride,
    int padding,
    int dilation,
    int groups,
    int bias) {

    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);
    int D_in = input.size(4);

    int C_out = weight.size(0);
    int K = weight.size(2); // Assuming square kernel (K x K x 1)

    // Stride, padding, dilation, and groups are provided as single integers
    // and need to be expanded to 3D if not already.
    int S = stride;
    int P = padding;
    int D = dilation;
    int G = groups;

    // Calculate output dimensions based on the formula:
    // output_dim = (input_dim - kernel_dim + 2 * padding) / stride + 1
    // For 3D convolution, the depth dimension (D_in) remains unchanged if the kernel depth is 1.
    int H_out = (H_in - K + 2 * P) / S + 1;
    int W_out = (W_in - K + 2 * P) / S + 1;
    int D_out = D_in; // Depth remains the same for a 3D kernel of size 1 in the depth dimension

    // Create the output tensor with the calculated dimensions
    torch::Tensor output = torch::zeros({N, C_out, H_out, W_out, D_out}, input.options());

    // Get the total number of elements in the output tensor
    int total_output_elements = N * C_out * H_out * W_out * D_out;

    const int block_size = 256;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv3d_asymmetric_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        weight.data_ptr<float>(),
        output.data_ptr<float>(),
        N, C_in, H_in, W_in, D_in,
        C_out, K, S, P, D,
        G, bias);

    return output;
}
"""

conv3d_asymmetric = load_inline(
    name="conv3d_asymmetric",
    cpp_sources=conv3d_asymmetric_cpp_source,
    functions=["conv3d_asymmetric_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the custom kernel
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels // groups, kernel_size, kernel_size, 1))
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.bias = bias
        self.conv3d_asymmetric = conv3d_asymmetric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Call the custom HIP kernel for the 3D convolution
        return self.conv3d_asymmetric.conv3d_asymmetric_hip(x, self.weight, self.stride, self.padding, self.dilation, self.groups, self.bias)