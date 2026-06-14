import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

conv2d_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath>

__global__ void conv2d_kernel(const float* input, const float* filter, float* output,
                              int N, int C_in, int H_in, int W_in,
                              int C_out, int K, int S, int P) {
    int n_idx = blockIdx.x;
    int c_out_idx = blockIdx.y;

    if (n_idx < N && c_out_idx < C_out) {
        int h_out = (H_in + 2 * P - K) / S + 1;
        int w_out = (W_in + 2 * P - K) / S + 1;

        for (int h_out_idx = threadIdx.x; h_out_idx < h_out; h_out_idx += blockDim.x) {
            for (int w_out_idx = 0; w_out_idx < w_out; ++w_out_idx) {
                float sum = 0.0f;
                for (int c_in_idx = 0; c_in_idx < C_in; ++c_in_idx) {
                    for (int k_h = 0; k_h < K; ++k_h) {
                        for (int k_w = 0; k_w < K; ++k_w) {
                            int h_in_idx = h_out_idx * S - P + k_h;
                            int w_in_idx = w_out_idx * S - P + k_w;

                            if (h_in_idx >= 0 && h_in_idx < H_in && w_in_idx >= 0 && w_in_idx < W_in) {
                                int input_idx = n_idx * C_in * H_in * W_in +
                                                c_in_idx * H_in * W_in +
                                                h_in_idx * W_in + w_in_idx;
                                int filter_idx = c_out_idx * C_in * K * K +
                                                 c_in_idx * K * K +
                                                 k_h * K + k_w;
                                sum += input[input_idx] * filter[filter_idx];
                            }
                        }
                    }
                }
                int output_idx = n_idx * C_out * h_out * w_out +
                                 c_out_idx * h_out * w_out +
                                 h_out_idx * w_out + w_out_idx;
                output[output_idx] = sum;
            }
        }
    }
}

torch::Tensor conv2d_hip(torch::Tensor input, torch::Tensor filter, int stride, int padding) {
    // Ensure tensors are on the same device and are contiguous
    input = input.contiguous();
    filter = filter.contiguous();

    // Get dimensions from input tensors
    int N = input.size(0);
    int C_in = input.size(1);
    int H_in = input.size(2);
    int W_in = input.size(3);

    int C_out = filter.size(0);
    int K = filter.size(2); // Assuming square kernel (K, K)

    // Calculate output dimensions
    int H_out = (H_in + 2 * padding - K) / stride + 1;
    int W_out = (W_in + 2 * padding - K) / stride + 1;

    // Create output tensor
    auto output = torch::empty({N, C_out, H_out, W_out}, input.options());

    // Define grid and block dimensions for kernel launch
    dim3 grid(N, C_out);
    dim3 block(16, 1); // Using a small block size for simplicity, can be tuned

    // Launch the HIP kernel
    hipLaunchKernelGGL(conv2d_kernel,
                       grid,
                       block,
                       0, // shared memory size (not used in this kernel)
                       0, // stream (0 for default stream)
                       input.data_ptr<float>(),
                       filter.data_ptr<float>(),
                       output.data_ptr<float>(),
                       N, C_in, H_in, W_in,
                       C_out, K, stride, padding);

    return output;
}
"""

conv2d = load_inline(
    name="conv2d",
    cpp_sources=conv2d_cpp_source,
    functions=["conv2d_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, num_classes, embed_dim=512, num_heads=8, num_layers=6, 
                 mlp_ratio=4.0, patch_size=4, in_channels=3, image_size=32):
        """
        Convolutional Vision Transformer (CViT) implementation.
        :param num_classes: Number of output classes for classification.
        :param embed_dim: Dimensionality of the embedding space.
        :param num_heads: Number of attention heads.
        :param num_layers: Number of transformer layers.
        :param mlp_ratio: Ratio of the MLP hidden dimension to the embedding dimension.
        :param patch_size: Size of the convolutional patches.
        :param in_channels: Number of input channels (e.g., 3 for RGB images).
        :param image_size: Height/width of the square input image.
        """
        super(ModelNew, self).__init__()

        self.patch_size = patch_size
        self.image_size = image_size
        self.embed_dim = embed_dim

        # Original conv1 layer parameters
        self.conv1_weight = nn.Parameter(torch.randn(embed_dim, in_channels, patch_size, patch_size))
        self.conv1_bias = nn.Parameter(torch.zeros(embed_dim))
        
        num_patches = (image_size // patch_size) ** 2  # Total number of patches after conv
        self.linear_proj = nn.Linear(embed_dim * num_patches, embed_dim)

        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=int(embed_dim * mlp_ratio),
                dropout=0.0,
                batch_first=True
            ) for _ in range(num_layers)
        ])

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.fc_out = nn.Linear(embed_dim, num_classes)

        # Store the loaded inline extension for use in forward pass
        self.custom_conv2d = conv2d

    def forward(self, x):
        """
        Forward pass of the CViT model.
        :param x: Input tensor of shape (B, C, H, W)
        :return: Output tensor of shape (B, num_classes)
        """
        B = x.size(0)

        # Call custom HIP kernel for conv1
        x = self.custom_conv2d.conv2d_hip(x, self.conv1_weight, self.patch_size, 0) + self.conv1_bias.view(1, -1, 1, 1)
        x = x.flatten(start_dim=1)         # (B, embed_dim * num_patches)
        x = self.linear_proj(x)            # (B, embed_dim)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat((cls_tokens, x.unsqueeze(1)), dim=1)  # (B, 2, embed_dim)

        for layer in self.transformer_layers:
            x = layer(x)

        return self.fc_out(x[:, 0])        # Use [CLS] token for classification