import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_scaling_min_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For -FLT_MAX

__global__ void conv2d_scaling_min_kernel(const float* conv_out_ptr, float* output_ptr,
                                         int N, int C_out, int H_out, int W_out,
                                         float scale_factor) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * H_out * W_out;

    if (idx < total_elements) {
        // Decompose idx into N, H_out, W_out coordinates
        int w_out = idx % W_out;
        int h_out = (idx / W_out) % H_out;
        int n = idx / (W_out * H_out);

        float current_min = FLT_MAX; // Initialize with a large value

        // Iterate over channels (C_out)
        for (int c_out = 0; c_out < C_out; ++c_out) {
            // Calculate linear index for conv_out_ptr (N, C_out, H_out, W_out)
            int conv_out_linear_idx = n * C_out * H_out * W_out +
                                      c_out * H_out * W_out +
                                      h_out * W_out +
                                      w_out;
            
            float val = conv_out_ptr[conv_out_linear_idx] * scale_factor;
            
            if (val < current_min) {
                current_min = val;
            }
        }
        
        // Calculate linear index for output_ptr (N, 1, H_out, W_out)
        int output_linear_idx = n * H_out * W_out + h_out * W_out + w_out;
        output_ptr[output_linear_idx] = current_min;
    }
}

torch::Tensor conv2d_scaling_min_hip(torch::Tensor conv_out, float scale_factor) {
    // Ensure input tensor is on the CUDA device and is contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    conv_out = conv_out.contiguous();

    // Get dimensions of the input tensor from the convolution layer
    // The input to this custom kernel is the output of the convolution layer
    // which has shape (N, C_out, H_out, W_out)
    int N = conv_out.size(0);
    int C_out = conv_out.size(1);
    int H_out = conv_out.size(2);
    int W_out = conv_out.size(3);

    // Create an output tensor with shape (N, 1, H_out, W_out)
    // The minimum is taken along the channel dimension (C_out), so the output
    // has only one channel.
    auto output = torch::zeros({N, 1, H_out, W_out}, conv_out.options());

    const int block_size = 256;
    const int total_output_elements = N * H_out * W_out;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv2d_scaling_min_kernel<<<num_blocks, block_size>>>(
        conv_out.data_ptr<float>(),     // Pointer to the convolution output data
        output.data_ptr<float>(),        // Pointer to the output data
        N, C_out, H_out, W_out,          // Dimensions passed to the kernel
        scale_factor                      // Scaling factor
    );

    return output;
}
"""

conv2d_scaling_min = load_inline(
    name="conv2d_scaling_min",
    cpp_sources=conv2d_scaling_min_cpp_source,
    functions=["conv2d_scaling_min_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size).cuda()
        self.scale_factor = scale_factor
        self.conv2d_scaling_min = conv2d_scaling_min

    def forward(self, x):
        x = x.cuda() # Ensure input tensor is on the CUDA device
        x = self.conv(x)
        # The custom HIP kernel performs the scaling and minimum operation
        # along the channel dimension.
        x = self.conv2d_scaling_min.conv2d_scaling_min_hip(x, self.scale_factor)
        return x