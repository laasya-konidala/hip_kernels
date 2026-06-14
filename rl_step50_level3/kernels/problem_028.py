import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

# Custom HIP kernel for patch extraction and linear transformation
patch_extract_linear_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void patch_extract_linear_kernel(const float* img, float* out, int B, int C, int H, int W, int p, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_patches = B * (H / p) * (W / p);

    if (idx < total_patches) {
        int b_idx = idx / ((H / p) * (W / p));
        int patch_idx = idx % ((H / p) * (W / p));

        int h_idx = patch_idx / (W / p);
        int w_idx = patch_idx % (W / p);

        int patch_offset = b_idx * C * H * W + h_idx * p * W * C + w_idx * p * C;

        // Extract patch and perform linear transformation
        // Each thread processes one element of the patch.
        for (int c = 0; c < C; ++c) {
            for (int ph = 0; ph < p; ++ph) {
                for (int pw = 0; pw < p; ++pw) {
                    int linear_idx = idx * dim + c * p * p + ph * p + pw;
                    int img_linear_idx = patch_offset + c * H * W + ph * W + pw;
                    out[linear_idx] = img[img_linear_idx];
                }
            }
        }
    }
}

torch::Tensor patch_extract_linear_hip(torch::Tensor img, int p, int dim) {
    // Input validation
    TORCH_CHECK(img.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(img.is_floating_point(), "Input tensor must be a floating-point type");
    TORCH_CHECK(img.dtype() == torch::kFloat32, "Input tensor must be float32");
    TORCH_CHECK(img.dim() == 4, "Input tensor must be 4-dimensional (B, C, H, W)");

    int B = img.size(0);
    int C = img.size(1);
    int H = img.size(2);
    int W = img.size(3);

    // Calculate the total number of patches
    int total_patches = B * (H / p) * (W / p);

    // Output tensor shape: (total_patches, dim)
    auto out = torch::zeros({total_patches, dim}, img.options());

    const int block_size = 256;
    const int num_blocks = (total_patches + block_size - 1) / block_size;

    patch_extract_linear_kernel<<<num_blocks, block_size>>>(
        img.data_ptr<float>(),
        out.data_ptr<float>(),
        B, C, H, W, p, dim
    );

    return out;
}
"""

# Custom HIP kernel for adding positional embeddings
add_pos_embedding_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void add_pos_embedding_kernel(const float* x, const float* pos_embedding, float* out, int B, int N, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = B * N * D;

    if (idx < total_elements) {
        int b_idx = idx / (N * D);
        int n_idx = (idx / D) % N;
        int d_idx = idx % D;

        // Positional embedding is (1, N+1, D), so we need to offset by 1 for patches (0 is for cls_token)
        out[idx] = x[idx] + pos_embedding[1 * (N + 1) * D + n_idx * D + d_idx];
    }
}

torch::Tensor add_pos_embedding_hip(torch::Tensor x, torch::Tensor pos_embedding) {
    // Input validation
    TORCH_CHECK(x.is_cuda(), "Input tensor 'x' must be on GPU");
    TORCH_CHECK(pos_embedding.is_cuda(), "Input tensor 'pos_embedding' must be on GPU");
    TORCH_CHECK(x.is_floating_point(), "Input tensor 'x' must be a floating-point type");
    TORCH_CHECK(pos_embedding.is_floating_point(), "Input tensor 'pos_embedding' must be a floating-point type");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor 'x' must be float32");
    TORCH_CHECK(pos_embedding.dtype() == torch::kFloat32, "Input tensor 'pos_embedding' must be float32");
    TORCH_CHECK(x.dim() == 3, "Input tensor 'x' must be 3-dimensional (B, N, D)");
    TORCH_CHECK(pos_embedding.dim() == 3, "Input tensor 'pos_embedding' must be 3-dimensional (1, N+1, D)");

    int B = x.size(0);
    int N = x.size(1);
    int D = x.size(2);

    // Output tensor shape: (B, N, D)
    auto out = torch::zeros_like(x);

    const int block_size = 256;
    const int num_blocks = (B * N * D + block_size - 1) / block_size;

    add_pos_embedding_kernel<<<num_blocks, block_size>>>(
        x.data_ptr<float>(),
        pos_embedding.data_ptr<float>(),
        out.data_ptr<float>(),
        B, N, D
    );

    return out;
}
"""

# Load the custom HIP kernels
patch_extract_linear = load_inline(
    name="patch_extract_linear",
    cpp_sources=patch_extract_linear_cpp_source,
    functions=["patch_extract_linear_hip"],
    verbose=True,
)

add_pos_embedding = load_inline(
    name="add_pos_embedding",
    cpp_sources=add_pos_embedding_cpp_source,
    functions=["add_pos_embedding_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, image_size, patch_size, num_classes, dim, depth, heads, mlp_dim, channels=3, dropout=0.1, emb_dropout=0.1):
        """
        Vision Transformer (ViT) model.

        :param image_size: The size of the input image (assumed to be square).
        :param patch_size: The size of each patch (assumed to be square).
        :param num_classes: The number of output classes.
        :param dim: The dimensionality of the embedding space.
        :param depth: The number of transformer layers.
        :param heads: The number of attention heads.
        :param mlp_dim: The dimensionality of the MLP (Multi-Layer Perceptron) in the transformer.
        :param channels: The number of channels in the input image (default is 3 for RGB).
        :param dropout: Dropout rate applied in the MLP.
        :param emb_dropout: Dropout rate applied to the embedded patches.
        """
        super(ModelNew, self).__init__()
        
        assert image_size % patch_size == 0, "Image dimensions must be divisible by the patch size."
        num_patches = (image_size // patch_size) ** 2
        patch_dim = channels * patch_size ** 2
        
        self.patch_size = patch_size
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.patch_to_embedding = nn.Linear(patch_dim, dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=mlp_dim, dropout=dropout),
            num_layers=depth
        )
        
        self.to_cls_token = nn.Identity()
        self.mlp_head = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, num_classes)
        )
    
    def forward(self, img):
        """
        Forward pass of the Vision Transformer.

        :param img: The input image tensor, shape (batch_size, channels, image_size, image_size).
        :return: The output tensor, shape (batch_size, num_classes).
        """
        p = self.patch_size
        
        # Use custom HIP kernel for patch extraction and linear transformation
        x = patch_extract_linear.patch_extract_linear_hip(img, p, self.patch_to_embedding.out_features)
        
        # Add class token
        cls_tokens = self.cls_token.expand(img.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        
        # Use custom HIP kernel for adding positional embeddings
        x = add_pos_embedding.add_pos_embedding_hip(x, self.pos_embedding)
        
        x = self.dropout(x)
        
        # PyTorch's nn.TransformerEncoder expects input shape (N, S, E)
        # where N is the batch size, S is the sequence length, and E is the embedding dimension.
        # Our x is already in this format (B, N+1, D).
        x = self.transformer(x)
        
        # Extract the cls_token representation
        x = self.to_cls_token(x[:, 0])
        return self.mlp_head(x)