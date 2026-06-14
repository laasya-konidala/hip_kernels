import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

max_pooling_3d_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX
#include <cmath>   // For floorf, ceilf

// Helper function to calculate output dimensions based on input dimensions, kernel size, stride, padding, dilation, and ceil_mode.
// This function is based on PyTorch's calculation for MaxPool3d.
void calculate_output_dimensions(
    int N, int C, int D_in, int H_in, int W_in,
    int kernel_size, int stride, int padding, int dilation, bool ceil_mode,
    int& D_out, int& H_out, int& W_out) {

    // Helper lambda to calculate output dimension for a given input dimension.
    auto calculate_dim = [](int input_dim, int kernel_size, int stride, int padding, int dilation, bool ceil_mode) {
        if (ceil_mode) {
            return std::ceil(static_cast<float>(input_dim + 2 * padding - dilation * (kernel_size - 1) - 1) / static_cast<float>(stride)) + 1;
        } else {
            return std::floor(static_cast<float>(input_dim + 2 * padding - dilation * (kernel_size - 1) - 1) / static_cast<float>(stride)) + 1;
        }
    };

    D_out = calculate_dim(D_in, kernel_size, stride, padding, dilation, ceil_mode);
    H_out = calculate_dim(H_in, kernel_size, stride, padding, dilation, ceil_mode);
    W_out = calculate_dim(W_in, kernel_size, stride, padding, dilation, ceil_mode);
}

// Kernel for Max Pooling 3D.
// This kernel takes an input tensor (N, C, D, H, W), applies max pooling
// with the specified kernel_size, stride, padding, dilation, and ceil_mode,
// and produces an output tensor (N, C, D_out, H_out, W_out).
__global__ void max_pooling_3d_kernel(
    const float* x_ptr,
    float* out_ptr,
    long* indices_ptr, // Can be nullptr if not returning indices
    int N, int C, int D_in, int H_in, int W_in,
    int kernel_size, int stride, int padding, int dilation, bool return_indices, bool ceil_mode) {

    // Calculate global index for the current output element.
    // The grid is flattened, so we need to map the 1D index to 5D (N, C, D_out, H_out, W_out).
    long total_output_elements = N * C * D_out * H_out * W_out;
    long idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_output_elements) {
        // Decompose the linear output index 'idx' into its NCDHW components.
        long temp_idx = idx;
        int w_out = temp_idx % W_out;
        temp_idx /= W_out;
        int h_out = temp_idx % H_out;
        temp_idx /= H_out;
        int d_out = temp_idx % D_out;
        temp_idx /= D_out;
        int c = temp_idx % C;
        temp_idx /= C;
        int n = temp_idx;

        float max_val = -FLT_MAX; // Initialize with a very small float value
        long max_idx_in_input = -1; // Initialize index for the max value in the input window

        // Calculate the starting indices in the input tensor for the current pooling window.
        int d_start = d_out * stride - padding;
        int h_start = h_out * stride - padding;
        int w_start = w_out * stride - padding;

        // Iterate over the kernel elements to find the maximum value.
        for (int kd = 0; kd < kernel_size; ++kd) {
            for (int kh = 0; kh < kernel_size; ++kh) {
                for (int kw = 0; kw < kernel_size; ++kw) {
                    int current_d_in = d_start + kd * dilation;
                    int current_h_in = h_start + kh * dilation;
                    int current_w_in = w_start + kw * dilation;

                    // Check if the current input index is within the bounds of the input tensor.
                    if (current_d_in >= 0 && current_d_in < D_in &&
                        current_h_in >= 0 && current_h_in < H_in &&
                        current_w_in >= 0 && current_w_in < W_in) {

                        // Calculate the linear index for the input element.
                        long input_linear_idx = n * (C * D_in * H_in * W_in) +
                                                c * (D_in * H_in * W_in) +
                                                current_d_in * (H_in * W_in) +
                                                current_h_in * W_in +
                                                current_w_in;

                        float current_val = x_ptr[input_linear_idx];

                        // Update max_val and max_idx_in_input if a larger value is found.
                        if (current_val > max_val) {
                            max_val = current_val;
                            max_idx_in_input = input_linear_idx;
                        }
                    }
                }
            }
        }

        // Store the maximum value in the output tensor.
        long output_linear_idx = n * (C * D_out * H_out * W_out) +
                                 c * (D_out * H_out * W_out) +
                                 d_out * (H_out * W_out) +
                                 h_out * W_out +
                                 w_out;
        out_ptr[output_linear_idx] = max_val;

        // If indices are requested, store the index of the maximum value.
        if (return_indices) {
            indices_ptr[output_linear_idx] = max_idx_in_input;
        }
    }
}

// PyTorch wrapper function that launches the HIP kernel for Max Pooling 3D.
torch::Tensor max_pooling_3d_hip(
    torch::Tensor x,
    int kernel_size,
    int stride,
    int padding,
    int dilation,
    bool return_indices,
    bool ceil_mode) {

    // Ensure the input tensor is on the CUDA device and is contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    x = x.contiguous();

    // Get input dimensions.
    int N = x.size(0);
    int C = x.size(1);
    int D_in = x.size(2);
    int H_in = x.size(3);
    int W_in = x.size(4);

    // If stride is 0, it's a common PyTorch convention to set it equal to kernel_size.
    if (stride == 0) {
        stride = kernel_size;
    }

    // Calculate output dimensions using the helper function.
    int D_out, H_out, W_out;
    calculate_output_dimensions(N, C, D_in, H_in, W_in, kernel_size, stride, padding, dilation, ceil_mode, D_out, H_out, W_out);

    // Create output tensors.
    // The output tensor 'out' will store the maximum values.
    // If 'return_indices' is true, an additional tensor 'indices' will store the indices of the maximum values.
    torch::Tensor out = torch::zeros({N, C, D_out, H_out, W_out}, x.options());
    torch::Tensor indices;

    if (return_indices) {
        // Indices tensor has the same shape as 'out' but with long data type.
        indices = torch::zeros({N, C, D_out, H_out, W_out}, x.options().dtype(torch::kLong));
    }

    // Get raw pointers to the tensor data.
    const float* x_data_ptr = x.data_ptr<float>();
    float* out_data_ptr = out.data_ptr<float>();
    // Pass nullptr if indices are not requested.
    long* indices_data_ptr = return_indices ? indices.data_ptr<long>() : nullptr;

    // Calculate kernel launch parameters.
    // The total number of elements in the output tensor is the total number of threads needed.
    long total_output_elements = N * C * D_out * H_out * W_out;
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel.
    max_pooling_3d_kernel<<<num_blocks, block_size>>>(
        x_data_ptr,
        out_data_ptr,
        indices_data_ptr,
        N, C, D_in, H_in, W_in,
        kernel_size, stride, padding, dilation, return_indices, ceil_mode
    );

    // If indices are requested, return both the output and the indices tensor.
    if (return_indices) {
        return std::make_tuple(out, indices);
    } else {
        return out;
    }
}
"""

max_pooling_3d = load_inline(
    name="max_pooling_3d",
    cpp_sources=max_pooling_3d_cpp_source,
    functions=["max_pooling_3d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, kernel_size: int, stride: int = None, padding: int = 0, dilation: int = 1, return_indices: bool = False, ceil_mode: bool = False):
        super(ModelNew, self).__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.dilation = dilation
        self.return_indices = return_indices
        self.ceil_mode = ceil_mode
        self.max_pooling_3d = max_pooling_3d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.max_pooling_3d.max_pooling_3d_hip(
            x,
            self.kernel_size,
            self.stride,
            self.padding,
            self.dilation,
            self.return_indices,
            self.ceil_mode
        )