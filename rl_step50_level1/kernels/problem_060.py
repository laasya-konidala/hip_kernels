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
    int N, int C_in, int W_in, int H_in, int D_in,
    int C_out, int K_w, int K_h, int K_d,
    int S_w, int S_h, int S_d,
    int P_w, int P_h, int P_d,
    int D_w, int D_h, int D_d,
    int W_out, int H_out, int D_out) {

    // Calculate global index for the current output element
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    // Total number of output elements
    int total_output_elements = N * C_out * W_out * H_out * D_out;

    if (idx < total_output_elements) {
        // Decompose the linear output index 'idx' into its NCDWH components
        int n = idx / (C_out * W_out * H_out * D_out);
        int c_out = (idx / (W_out * H_out * D_out)) % C_out;
        int w_out = (idx / (H_out * D_out)) % W_out;
        int h_out = (idx / D_out) % H_out;
        int d_out = idx % D_out;

        // Initialize accumulator for the current output element
        float sum = 0.0f;

        // Calculate the starting indices for the input slice that corresponds to the current output element
        // These are the coordinates of the top-left-front corner of the input slice
        int w_start = w_out * S_w - P_w;
        int h_start = h_out * S_h - P_h;
        int d_start = d_out * S_d - P_d;

        // Iterate over the input channels (C_in) and the kernel elements (K_w, K_h, K_d)
        // Each thread processes one (c_in, k_w, k_h, k_d) combination
        for (int c_in = 0; c_in < C_in; ++c_in) {
            for (int k_w = 0; k_w < K_w; ++k_w) {
                for (int k_h = 0; k_h < K_h; ++k_h) {
                    for (int k_d = 0; k_d < K_d; ++k_d) {
                        // Calculate the input coordinates for the current kernel element
                        // Dilation is applied by multiplying the kernel index by D_x
                        int w_in = w_start + k_w * D_w;
                        int h_in = h_start + k_h * D_h;
                        int d_in = d_start + k_d * D_d;

                        // Check if the current input coordinate (w_in, h_in, d_in) is within the bounds of the input tensor
                        if (w_in >= 0 && w_in < W_in && h_in >= 0 && h_in < H_in && d_in >= 0 && d_in < D_in) {
                            // Calculate the linear index for the input element
                            int input_idx = n * (C_in * W_in * H_in * D_in) +
                                            c_in * (W_in * H_in * D_in) +
                                            w_in * (H_in * D_in) +
                                            h_in * D_in +
                                            d_in;

                            // Calculate the linear index for the weight element
                            // The weight tensor is indexed by (c_out, c_in, k_w, k_h, k_d)
                            int weight_idx = c_out * (C_in * K_w * K_h * K_d) +
                                            c_in * (K_w * K_h * K_d) +
                                            k_w * (K_h * K_d) +
                                            k_h * K_d +
                                            k_d;

                            // Perform the element-wise multiplication and add to the accumulator
                            sum += input[input_idx] * weight[weight_idx];
                        }
                    }
                }
            }
        }

        // Store the accumulated sum in the output tensor
        // The output tensor is indexed by (n, c_out, w_out, h_out, d_out)
        int output_idx = n * (C_out * W_out * H_out * D_out) +
                        c_out * (W_out * H_out * D_out) +
                        w_out * (H_out * D_out) +
                        h_out * D_out +
                        d_out;
        output[output_idx] = sum;
    }
}

// PyTorch wrapper function that launches the HIP kernel
torch::Tensor conv3d_asymmetric_hip(
    torch::Tensor input,
    torch::Tensor weight,
    int stride_w, int stride_h, int stride_d,
    int padding_w, int padding_h, int padding_d,
    int dilation_w, int dilation_h, int dilation_d) {

    // Ensure tensors are on the same device and are contiguous
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel
    input = input.contiguous();
    weight = weight.contiguous();

    // Get dimensions from the input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int W_in = input.size(2);
    int H_in = input.size(3);
    int D_in = input.size(4);

    int C_out = weight.size(0);
    int K_w = weight.size(2); // Kernel width
    int K_h = weight.size(3); // Kernel height
    int K_d = weight.size(4); // Kernel depth

    // Output dimensions are calculated based on the input dimensions, kernel size, stride, padding, and dilation
    // These formulas are standard for 3D convolutions
    int W_out = (W_in + 2 * padding_w - dilation_w * (K_w - 1) - 1) / stride_w + 1;
    int H_out = (H_in + 2 * padding_h - dilation_h * (K_h - 1) - 1) / stride_h + 1;
    int D_out = (D_in + 2 * padding_d - dilation_d * (K_d - 1) - 1) / stride_d + 1;

    // Create an empty output tensor on the same device and with the same data type as the input
    auto output = torch::empty({N, C_out, W_out, H_out, D_out}, input.options());

    // Get raw pointers to the tensor data
    const float* input_ptr = input.data_ptr<float>();
    const float* weight_ptr = weight.data_ptr<float>();
    float* output_ptr = output.data_ptr<float>();

    // Calculate the total number of output elements
    int total_output_elements = N * C_out * W_out * H_out * D_out;

    // Define block and grid dimensions for kernel launch
    const int block_size = 256; // A common block size for GPUs
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    conv3d_asymmetric_kernel<<<num_blocks, block_size>>>(
        input_ptr, weight_ptr, output_ptr,
        N, C_in, W_in, H_in, D_in,
        C_out, K_w, K_h, K_d,
        stride_w, stride_h, stride_d,
        padding_w, padding_h, padding_d,
        dilation_w, dilation_h, dilation_d,
        W_out, H_out, D_out
    );

    return output;
}
"""

# Load the HIP kernel and its Python wrapper
conv3d_asymmetric = load_inline(
    name="conv3d_asymmetric",
    cpp_sources=conv3d_asymmetric_kernel_source,
    functions=["conv3d_asymmetric_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1, bias: bool = False):
        super(ModelNew, self).__init__()
        # Initialize the weight tensor for the convolution
        # The weight tensor has shape (out_channels, in_channels, kernel_width, kernel_height, kernel_depth)
        self.weight = nn.Parameter(torch.randn(out_channels, in_channels, *kernel_size))
        # Initialize the bias tensor if required
        if bias:
            self.bias = nn.Parameter(torch.randn(out_channels))
        else:
            self.bias = None
        # Store other parameters for the convolution operation
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        # Store a reference to the loaded HIP function
        self.conv3d_asymmetric_hip = conv3d_asymmetric

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Ensure the input tensor is on the CUDA device
        if not x.is_cuda:
            x = x.cuda()

        # The weight tensor is already on the CUDA device as it's a parameter of the module
        # Extract kernel dimensions from the stored weight tensor
        K_w, K_h, K_d = self.weight.shape[2:]

        # Call the custom HIP convolution function
        # The stride, padding, and dilation parameters are passed as individual integers
        # The kernel dimensions (K_w, K_h, K_d) are part of the weight tensor shape
        output = self.conv3d_asymmetric_hip.conv3d_asymmetric_hip(
            x,
            self.weight,
            self.stride, self.stride, self.stride, # Stride for W, H, D
            self.padding, self.padding, self.padding, # Padding for W, H, D
            self.dilation, self.dilation, self.dilation, # Dilation for W, H, D
        )

        # If bias is enabled, add the bias tensor to the output
        if self.bias is not None:
            # The bias tensor has shape (out_channels)
            # It needs to be broadcasted to match the shape of the output tensor
            # The output shape is (N, C_out, W_out, H_out, D_out)
            # The bias is added along dimension 1 (C_out)
            output = output + self.bias.view(1, -1, 1, 1, 1)

        return output

# Test code
batch_size = 16
in_channels = 3
out_channels = 64
kernel_size = (3, 5, 7)  # Asymmetric kernel
width = 64
height = 64
depth = 64

def get_inputs():
    x = torch.rand(batch_size, in_channels, width, height, depth)
    return [x]

def get_init_inputs():
    return [in_channels, out_channels, kernel_size]  # Provide in_channels, out_channels, kernel_size for initialization