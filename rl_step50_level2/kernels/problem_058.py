import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Define the HIP kernel source code
hip_kernel_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf, logf, fmaxf, fminf

// Fused kernel for LogSumExp (dim=1, keepdim=True), HardSwish, subtraction, and clamp.
// This kernel takes an input tensor of shape (N, C, D, H, W),
// applies the operations along the channel dimension (C),
// and produces an output tensor of shape (N, 1, D, H, W).
__global__ void fused_logsumexp_hardswish_sub_clamp_kernel(
    const float* conv_out_ptr, // Input from conv_transpose (N, C, D, H, W)
    const float* bias_ptr,      // Bias tensor (1, 1, 1, 1)
    float* output_ptr,          // Output tensor (N, 1, D, H, W)
    int N, int C, int D, int H, int W, float min_val, float max_val) {

    // Each thread processes one (N, D, H, W) coordinate in the output tensor.
    // The total number of output elements is N * D * H * W.
    long long total_output_elements = (long long)N * D * H * W;
    long long out_idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (out_idx < total_output_elements) {
        // Map out_idx to (n, d, h, w) coordinates
        long long current_out_idx = out_idx;
        int w = current_out_idx % W;
        current_out_idx /= W;
        int h = current_out_idx % H;
        current_out_idx /= H;
        int d = current_out_idx % D;
        current_out_idx /= D;
        int n = current_out_idx;

        // --- LogSumExp calculation (dim=1, keepdim=True) ---
        // Calculate the sum of exponentials for the current (n, d, h, w) location.
        // This is equivalent to sum_c(exp(conv_out[n][c][d][h][w])).
        float sum_exp_val = 0.0f;
        for (int c = 0; c < C; ++c) {
            // Calculate the linear index for conv_out[n][c][d][h][w]
            long long conv_out_linear_idx = (long long)n * C * D * H * W +
                                            (long long)c * D * H * W +
                                            (long long)d * H * W +
                                            (long long)h * W +
                                            (long long)w;
            sum_exp_val += expf(conv_out_ptr[conv_out_linear_idx]);
        }

        // Calculate LogSumExp: log(sum_exp_val)
        float logsumexp_result = logf(sum_exp_val);

        // --- HardSwish calculation ---
        // HardSwish(x) = x * sigmoid(x + 3) / 6
        // where x is the result of LogSumExp.
        float hardswish_arg_for_sigmoid = logsumexp_result + 3.0f;
        float sigmoid_val = 1.0f / (1.0f + expf(-hardswish_arg_for_sigmoid));
        float hardswish_result = logsumexp_result * sigmoid_val / 6.0f;

        // --- Subtraction ---
        // Subtract the bias. The bias is broadcasted to match the output shape.
        float subtracted_result = hardswish_result - bias_ptr[0];

        // --- Clamp ---
        // Clamp the result between min_val and max_val.
        float clamped_result = fmaxf(min_val, fminf(subtracted_result, max_val));

        // Store the final result in the output tensor.
        // The output tensor has shape (N, 1, D, H, W), so its linear index is
        // n * (1 * D * H * W) + 0 * (D * H * W) + d * (H * W) + h * W + w.
        long long output_linear_idx = (long long)n * D * H * W +
                                     (long long)d * H * W +
                                     (long long)h * W +
                                     (long long)w;
        output_ptr[output_linear_idx] = clamped_result;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor fused_logsumexp_hardswish_sub_clamp_hip(
    torch::Tensor conv_out,
    torch::Tensor bias,
    float min_val,
    float max_val) {

    // Ensure tensors are on the same device and are contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    conv_out = conv_out.contiguous();
    bias = bias.contiguous();

    // Get dimensions from the input tensors.
    // conv_out is expected to be (N, C, D, H, W)
    int N = conv_out.size(0);
    int C = conv_out.size(1);
    int D = conv_out.size(2);
    int H = conv_out.size(3);
    int W = conv_out.size(4);

    // Create the output tensor with shape (N, 1, D, H, W) on the same device and with the same data type as input 'conv_out'.
    auto output = torch::zeros({N, 1, D, H, W}, conv_out.options());

    // Define block and grid dimensions for kernel launch.
    // Each thread processes one (N, D, H, W) coordinate.
    long long total_output_elements = (long long)N * D * H * W;
    const int block_size = 256; // A common block size, adjust for optimal performance
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel.
    // The kernel expects pointers to float data.
    fused_logsumexp_hardswish_sub_clamp_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // Pointer to conv_transpose output data
        bias.data_ptr<float>(),          // Pointer to bias data
        output.data_ptr<float>(),        // Pointer to output data
        N, C, D, H, W,                  // Dimensions passed to the kernel
        min_val,                        // Min value for clamping
        max_val                         // Max value for clamping
    );

    return output;
}
"""

# Load the HIP kernel using torch.utils.cpp_extension.load_inline
fused_ops = load_inline(
    name="fused_logsumexp_hardswish_sub_clamp",
    cpp_sources=hip_kernel_source,
    functions=["fused_logsumexp_hardswish_sub_clamp_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    """
    Optimized model that performs a 3D transposed convolution, then a fused
    LogSumExp (dim=1, keepdim=True), HardSwish, subtraction, and clamp operations
    using a custom HIP kernel for improved performance on AMD GPUs.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, bias_shape):
        super(ModelNew, self).__init__()
        # Initialize the transposed convolution layer and move it to the GPU
        self.conv_transpose = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride, padding=padding).cuda()
        # Initialize the bias parameter and move it to the GPU
        self.bias = nn.Parameter(torch.randn(1, 1, 1, 1)).cuda()
        # Store a reference to the fused HIP operations
        self.fused_hip_ops = fused_ops

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Perform the transposed convolution operation
        x = self.conv_transpose(x)

        # Call the fused HIP kernel for LogSumExp, HardSwish, subtraction, and clamp.
        # The bias tensor (1, 1, 1, 1) is correctly handled by the kernel logic
        # which broadcasts its single element across the entire output.
        # The min_val and max_val for clamp are fixed at -1 and 1 as per the original model.
        x = self.fused_hip_ops.fused_logsumexp_hardswish_sub_clamp_hip(x, self.bias, -1.0, 1.0)
        
        return x

batch_size = 128
in_channels = 3
out_channels = 16
depth, height, width = 16, 32, 32
kernel_size = 3
stride = 2
padding = 1
bias_shape = (1, 1, 1, 1)  

def get_inputs():
    return [torch.rand(batch_size, in_channels, depth, height, width)]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size, stride, padding, bias_shape]