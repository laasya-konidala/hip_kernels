import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv_transpose_mish_add_hardtanh_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <cmath> // For tanhf, expf, logf, fmaxf, fminf

// Helper function for Mish activation: x * tanh(softplus(x)) where softplus(x) = log(1 + exp(x))
__device__ inline float mish_activation(float x) {
    // softplus(x) = logf(1.0f + expf(x))
    float softplus_x = logf(1.0f + expf(x));
    // Mish(x) = x * tanhf(softplus_x)
    return x * tanhf(softplus_x);
}

// Helper function for Hardtanh activation: clamps the input between min_val and max_val
__device__ inline float hardtanh_activation(float x, float min_val, float max_val) {
    return fmaxf(min_val, fminf(x, max_val));
}

__global__ void conv_transpose_mish_add_hardtanh_scale_kernel(
    const float* input,
    const float* add_value_tensor,
    const float* scale_tensor,
    float* output,
    int N, int C, int H, int W,
    float add_value_scalar,
    float scale_scalar,
    float hardtanh_min,
    float hardtanh_max
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = N * C * H * W;

    if (idx < total_elements) {
        // Calculate the channel index (c) from the flattened index (idx)
        // For an NCHW tensor, the channel index 'c' for element 'idx' is:
        // idx = n * (C*H*W) + c * (H*W) + h * W + w
        // So, c_idx = (idx / (H*W)) % C;
        int c_idx = (idx / (H * W)) % C;

        // Load the input value
        float val = input[idx];

        // 1. Mish activation
        val = mish_activation(val);

        // 2. Add a value (element-wise or scalar)
        if (add_value_tensor) {
            // Element-wise addition (assuming add_value_tensor is of shape N, C, H, W)
            // Calculate the corresponding index in the add_value_tensor
            // The index in add_value_tensor for element 'idx' is the same as 'idx'.
            val = val + add_value_tensor[idx];
        } else {
            // Scalar addition
            val = val + add_value_scalar;
        }

        // 3. Hardtanh activation
        val = hardtanh_activation(val, hardtanh_min, hardtanh_max);

        // 4. Scaling (element-wise or scalar)
        if (scale_tensor) {
            // Element-wise scaling (assuming scale_tensor is of shape N, C, H, W)
            // Calculate the corresponding index in the scale_tensor
            // The index in scale_tensor for element 'idx' is the same as 'idx'.
            val = val * scale_tensor[idx];
        } else {
            // Scalar scaling
            val = val * scale_scalar;
        }

        output[idx] = val;
    }
}

torch::Tensor conv_transpose_mish_add_hardtanh_scale_hip(
    torch::Tensor input,
    torch::Tensor add_value_tensor,
    torch::Tensor scale_tensor,
    float add_value_scalar,
    float scale_scalar,
    float hardtanh_min,
    float hardtanh_max
) {
    // Ensure input tensor is on the CUDA device
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get dimensions of the input tensor
    int N = input.size(0);
    int C = input.size(1);
    int H = input.size(2);
    int W = input.size(3);

    // Create an empty output tensor with the same shape and data type as the input
    auto output = torch::empty_like(input);

    // Determine whether add_value_tensor and scale_tensor are provided and have matching shapes
    // If not provided, they will be nullptr in the kernel launch.
    const float* add_value_ptr = nullptr;
    if (add_value_tensor.defined()) {
        if (add_value_tensor.is_cuda()) {
            add_value_ptr = add_value_tensor.data_ptr<float>();
        } else {
            add_value_tensor = add_value_tensor.cuda();
            add_value_ptr = add_value_tensor.data_ptr<float>();
        }
    }

    const float* scale_ptr = nullptr;
    if (scale_tensor.defined()) {
        if (scale_tensor.is_cuda()) {
            scale_ptr = scale_tensor.data_ptr<float>();
        } else {
            scale_tensor = scale_tensor.cuda();
            scale_ptr = scale_tensor.data_ptr<float>();
        }
    }

    // Calculate kernel launch parameters
    int total_elements = N * C * H * W;
    const int block_size = 256;
    const int num_blocks = (total_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv_transpose_mish_add_hardtanh_scale_kernel<<<num_blocks, block_size>>>(
        input.data_ptr<float>(),
        add_value_ptr,
        scale_ptr,
        output.data_ptr<float>(),
        N, C, H, W,
        add_value_scalar,
        scale_scalar,
        hardtanh_min,
        hardtanh_max
    );

    return output;
}
"""

conv_transpose_mish_add_hardtanh_scale = load_inline(
    name="conv_transpose_mish_add_hardtanh_scale",
    cpp_sources=conv_transpose_mish_add_hardtanh_scale_cpp_source,
    functions=["conv_transpose_mish_add_hardtanh_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, output_padding, add_value, scale):
        super(ModelNew, self).__init__()
        self.conv_transpose = nn.ConvTranspose2d(in_channels, out_channels, kernel_size, stride, padding, output_padding)
        self.add_value = add_value
        self.scale = scale
        self.hardtanh_min = -1.0
        self.hardtanh_max = 1.0
        self.conv_transpose_mish_add_hardtanh_scale = conv_transpose_mish_add_hardtanh_scale

    def forward(self, x):
        # Perform the transposed convolution operation
        x = self.conv_transpose(x)
        
        # Call the fused HIP kernel for Mish, Add, Hardtanh, and Scaling
        # The add_value and scale are provided as scalars, so we pass them as such.
        # The hardtanh_min and hardtanh_max are also provided as scalars.
        x = self.conv_transpose_mish_add_hardtanh_scale.conv_transpose_mish_add_hardtanh_scale_hip(
            x,
            torch.empty(0), # Empty tensor for add_value_tensor (scalar addition)
            torch.empty(0), # Empty tensor for scale_tensor (scalar scaling)
            self.add_value,
            self.scale,
            self.hardtanh_min,
            self.hardtanh_max
        )
        
        return x