import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_batch_norm_avgpool_avgpool_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Fused kernel for Batch Normalization, AvgPool3d (kernel_size=2, stride=2), and AvgPool3d (kernel_size=2, stride=2)
// This kernel takes the output of a 3D transposed convolution (N, C, D, H, W),
// applies batch normalization, then two consecutive AvgPool3d layers with kernel_size=2 and stride=2,
// and produces the final output (N, C, D/4, H/4, W/4).
__global__ void fused_batch_norm_avgpool_avgpool_kernel(
    const float* input,
    const float* running_mean,
    const float* running_var,
    const float* weight,
    const float* bias,
    float* output,
    int N, int C, int D_in, int H_in, int W_in,
    float epsilon,
    int D_out, int H_out, int W_out) {

    // Each thread processes one element in the final output tensor (N, C, D/4, H/4, W/4)
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_output_elements = N * C * D_out * H_out * W_out;

    if (idx < total_output_elements) {
        // Decompose idx into (n, c, d_out, h_out, w_out) coordinates
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int d_out = (idx / (W_out * H_out)) % D_out;
        int c = (idx / (W_out * H_out * D_out)) % C;
        int n = idx / (W_out * H_out * D_out * C);

        // Calculate the starting indices in the input tensor (N, C, D, H, W)
        // for the 2x2x2 window that will be averaged by the first AvgPool3d.
        // The first AvgPool3d has kernel_size=2 and stride=2, so the window
        // for output element (d_out, h_out, w_out) starts at (2*d_out, 2*h_out, 2*w_out).
        int d_start = 2 * d_out;
        int h_start = 2 * h_out;
        int w_start = 2 * w_out;

        // Initialize sum for the first AvgPool3d window
        float sum_for_avgpool1 = 0.0f;
        int num_elements_in_avgpool1_window = 2 * 2 * 2; // 2x2x2 window

        // Iterate over the 2x2x2 window for the first AvgPool3d
        for (int dd = 0; dd < 2; ++dd) {
            for (int hh = 0; hh < 2; ++hh) {
                for (int ww = 0; ww < 2; ++ww) {
                    int current_d = d_start + dd;
                    int current_h = h_start + hh;
                    int current_w = w_start + ww;

                    // Calculate linear index for input (N, C, D_in, H_in, W_in)
                    // The input tensor is NCDHW, so the index is n * (C*D_in*H_in*W_in) + c * (D_in*H_in*W_in) + current_d * (H_in*W_in) + current_h * W_in + current_w
                    int input_idx = n * C * D_in * H_in * W_in + c * D_in * H_in * W_in + current_d * H_in * W_in + current_h * W_in + current_w;
                    sum_for_avgpool1 += input[input_idx];
                }
            }
        }

        // Calculate average for the first AvgPool3d window
        float avg_val_after_avgpool1 = sum_for_avgpool1 / num_elements_in_avgpool1_window;

        // Apply Batch Normalization to avg_val_after_avgpool1
        // Batch Normalization formula: y = gamma * (x - mu) / sqrt(variance + epsilon) + beta
        // where x is the input to BN, mu is running_mean, variance is running_var, gamma is weight, beta is bias.
        float bn_output = weight[c] * (avg_val_after_avgpool1 - running_mean[c]) / sqrtf(running_var[c] + epsilon) + bias[c];

        // The second AvgPool3d also has kernel_size=2 and stride=2, and it operates on the output of the first AvgPool3d.
        // Since the first AvgPool3d already reduced the spatial dimensions by a factor of 2,
        // the second AvgPool3d will further reduce them by a factor of 2, effectively
        // reducing the original dimensions by a factor of 4.
        // The window for the second AvgPool3d starts at (2*d_out, 2*h_out, 2*w_out) in the output of the first AvgPool3d,
        // which corresponds to (4*d_out, 4*h_out, 4*w_out) in the original input space.
        // However, since we are operating on the output of the first AvgPool3d, which has dimensions (D_in/2, H_in/2, W_in/2),
        // the starting indices for the second AvgPool3d window are simply (d_out, h_out, w_out).

        // Initialize sum for the second AvgPool3d window
        float sum_for_avgpool2 = 0.0f;
        int num_elements_in_avgpool2_window = 2 * 2 * 2; // 2x2x2 window

        // Iterate over the 2x2x2 window for the second AvgPool3d
        for (int dd = 0; dd < 2; ++dd) {
            for (int hh = 0; hh < 2; ++hh) {
                for (int ww = 0; ww < 2; ++ww) {
                    int current_d = d_out + dd;
                    int current_h = h_out + hh;
                    int current_w = w_out + ww;

                    // Calculate linear index for the output of the first AvgPool3d (N, C, D_in/2, H_in/2, W_in/2)
                    // The index is n * (C*D_in/2*H_in/2*W_in/2) + c * (D_in/2*H_in/2*W_in/2) + current_d * (H_in/2*W_in/2) + current_h * W_in/2 + current_w
                    int avgpool1_output_idx = n * C * D_in * H_in * W_in / 8 + c * D_in * H_in * W_in / 8 + current_d * H_in * W_in / 4 + current_h * W_in / 2 + current_w;
                    sum_for_avgpool2 += input[avgpool1_output_idx]; // Note: input here refers to the output of the first AvgPool3d
                }
            }
        }

        // Calculate average for the second AvgPool3d window
        float avg_val_after_avgpool2 = sum_for_avgpool2 / num_elements_in_avgpool2_window;

        // Store the final result in the output tensor
        // The output tensor has dimensions (N, C, D_out, H_out, W_out)
        // The index is n * (C*D_out*H_out*W_out) + c * (D_out*H_out*W_out) + d_out * (H_out*W_out) + h_out * W_out + w_out
        int output_idx = n * C * D_out * H_out * W_out + c * D_out * H_out * W_out + d_out * H_out * W_out + h_out * W_out + w_out;
        output[output_idx] = avg_val_after_avgpool2;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_batch_norm_avgpool_avgpool_hip(
    torch::Tensor input,
    torch::Tensor running_mean,
    torch::Tensor running_var,
    torch::Tensor weight,
    torch::Tensor bias,
    float epsilon) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    running_mean = running_mean.contiguous();
    running_var = running_var.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensor
    // Input tensor is the output of the transposed convolution (N, C, D, H, W)
    int N = input.size(0);
    int C = input.size(1);
    int D_in = input.size(2);
    int H_in = input.size(3);
    int W_in = input.size(4);

    // Calculate output dimensions for the two AvgPool3d layers
    // Each AvgPool3d with kernel_size=2 and stride=2 reduces the spatial dimensions by a factor of 2.
    int D_out = D_in / 4; // First AvgPool3d: D_in/2, Second AvgPool3d: (D_in/2)/2 = D_in/4
    int H_out = H_in / 4; // First AvgPool3d: H_in/2, Second AvgPool3d: (H_in/2)/2 = H_in/4
    int W_out = W_in / 4; // First AvgPool3d: W_in/2, Second AvgPool3d: (W_in/2)/2 = W_in/4

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty({N, C, D_out, H_out, W_out}, input.options());

    // Get raw pointers to tensor data
    const float* input_ptr = input.data_ptr<float>();
    const float* running_mean_ptr = running_mean.data_ptr<float>();
    const float* running_var_ptr = running_var.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    const float* bias_ptr = bias.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size, adjust for optimal performance
    int total_output_elements = N * C * D_out * H_out * W_out;
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    fused_batch_norm_avgpool_avgpool_kernel<<<num_blocks, block_size>>>(
        input_ptr,
        running_mean_ptr,
        running_var_ptr,
        weight_ptr,
        bias_ptr,
        output_ptr,
        N, C, D_in, H_in, W_in,
        epsilon,
        D_out, H_out, W_out
    );

    return output;
}
"""

fused_batch_norm_avgpool_avgpool = load_inline(
    name="fused_batch_norm_avgpool_avgpool",
    cpp_sources=conv_transpose_batch_norm_avgpool_avgpool_cpp_source,
    functions=["fused_batch_norm_avgpool_avgpool_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, then a fused
    Batch Normalization, AvgPool3d (kernel_size=2, stride=2), and AvgPool3d (kernel_size=2, stride=2)
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        
        # Store parameters for the fused kernel
        self.running_mean = self.conv_transpose.running_mean
        self.running_var = self.conv_transpose.running_var
        self.weight = self.conv_transpose.weight
        self.bias = self.conv_transpose.bias
        self.epsilon = self.conv_transpose.eps
        
        # Store a reference to the fused HIP operation
        self.fused_op = fused_batch_norm_avgpool_avgpool

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the 3D transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for Batch Normalization and two AvgPool3d layers
        # The running_mean, running_var, weight, and bias are parameters of the BatchNorm3d layer
        # which are typically learned during training. For the fused kernel, we pass the
        # running_mean and running_var from the BatchNorm3d layer, and the weight and bias
        # from the ConvTranspose3d layer (assuming they are the same for the fusion to be valid).
        # The epsilon is a small constant for Batch Normalization to avoid division by zero.
        x = self.fused_op.fused_batch_norm_avgpool_avgpool_hip(x, self.running_mean, self.running_var, self.weight, self.bias, self.epsilon)
        
        return x

batch_size = 64
in_channels = 3
out_channels = 16
depth, height, width = 32, 32, 32
kernel_size = 3
stride = 2
padding = 1
bias_shape = (out_channels, 1, 1, 1)

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height,