import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

matmul_maxpool_sum_scale_cpp_source = """
#include <hip/hip_runtime.h>
#include <float.h> // For FLT_MAX

__global__ void matmul_maxpool_sum_scale_kernel(
    const float* matmul_weights,
    const float* matmul_bias,
    const float* input,
    float* output,
    int batch_size,
    int in_features,
    int out_features,
    int kernel_size,
    float scale_factor) {

    // Each block processes one output element (batch_size, out_features)
    int out_idx = blockIdx.x;

    if (out_idx < batch_size * out_features) {
        int batch = out_idx / out_features;
        int out_feat = out_idx % out_features;

        // Calculate the starting index for the input features for this output feature
        int input_start_idx = batch * in_features;

        // Calculate the starting index for the weights for this output feature
        int weights_start_idx = out_feat * in_features;

        // Perform matrix multiplication for one output element (batch, out_feat)
        // This computes the dot product of input[batch, :] and matmul_weights[out_feat, :]
        float matmul_result = 0.0f;
        for (int i = 0; i < in_features; ++i) {
            matmul_result += input[input_start_idx + i] * matmul_weights[weights_start_idx + i];
        }

        // Add bias (if bias is non-zero, which it is in PyTorch's nn.Linear)
        matmul_result += matmul_bias[out_feat];

        // The MaxPool1d(kernel_size=2) on a 1D tensor of length 'out_features'
        // with stride=kernel_size (default) will produce a tensor of length
        // out_features // kernel_size. For kernel_size=2, this is simply out_features / 2.
        // The 'squeeze(1)' after unsqueeze(1) doesn't change the tensor shape for MaxPool1d.
        // So, we need to find the maximum of two consecutive elements for the current 'out_feat'.
        // The index 'out_feat' corresponds to the 'out_features' dimension post-matmul.
        // For maxpooling, we need to consider pairs (out_feat, out_feat+1).
        float max_val = -FLT_MAX; // Initialize with a very small float value

        // Calculate the pair of elements to maxpool
        int pool_idx1 = out_feat;
        int pool_idx2 = out_feat + 1;

        // Ensure pool_idx2 is within bounds
        if (pool_idx2 < out_features) {
            // Compare the two values and store the maximum
            if (matmul_result > max_val) {
                max_val = matmul_result;
            }
            // The second element of the pair (pool_idx2) will be processed by another thread
            // for the next out_feat. So, we don't need to explicitly check matmul_result[pool_idx2]
            // here as it will be handled by the thread responsible for out_feat+1.
        } else {
            // If pool_idx2 is out of bounds, only pool_idx1 is valid for maxpooling.
            // This typically happens for the last element when out_features is odd.
            if (matmul_result > max_val) {
                max_val = matmul_result;
            }
        }

        // The sum operation in the original PyTorch code is torch.sum(x, dim=1).
        // Since 'x' after maxpooling has shape (batch_size, out_features // kernel_size),
        // and we are processing one element per thread (flattened index out_idx),
        // the sum for the current batch is simply the max_val we computed.
        // The subsequent scaling operation is x = x * scale_factor.
        float final_result = max_val * scale_factor;

        // Store the final result in the output tensor
        // The output tensor has shape (batch_size, out_features // kernel_size).
        // The flattened index for (batch, out_feat // kernel_size) is:
        // batch * (out_features // kernel_size) + (out_feat // kernel_size)
        // However, since we are processing one element per thread and out_idx is already
        // the flattened index for the output tensor, we can directly use out_idx.
        output[out_idx] = final_result;
    }
}

torch::Tensor matmul_maxpool_sum_scale_hip(
    torch::Tensor matmul_weights,
    torch::Tensor matmul_bias,
    torch::Tensor input,
    int kernel_size,
    float scale_factor) {

    // Ensure tensors are on the GPU
    if (!matmul_weights.is_cuda()) {
        matmul_weights = matmul_weights.cuda();
    }
    if (!matmul_bias.is_cuda()) {
        matmul_bias = matmul_bias.cuda();
    }
    if (!input.is_cuda()) {
        input = input.cuda();
    }

    // Get dimensions from the input tensors
    int batch_size = input.size(0);
    int in_features = input.size(1);
    int out_features = matmul_weights.size(0);

    // Output shape after MaxPool1d(kernel_size=2) on a 1D tensor of length 'out_features'
    // with stride=kernel_size (default) is out_features // kernel_size.
    // For kernel_size=2, this is simply out_features / 2.
    int out_features_pooled = out_features / kernel_size;

    // Output tensor shape: (batch_size, out_features_pooled)
    auto output = torch::zeros({batch_size, out_features_pooled}, input.options());

    // Each block processes one output element (batch_size, out_features_pooled)
    int total_output_elements = batch_size * out_features_pooled;
    const int block_size = 256;
    const int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel
    matmul_maxpool_sum_scale_kernel<<<num_blocks, block_size>>>(
        matmul_weights.data_ptr<float>(),
        matmul_bias.data_ptr<float>(),
        input.data_ptr<float>(),
        output.data_ptr<float>(),
        batch_size,
        in_features,
        out_features,
        kernel_size,
        scale_factor
    );

    return output;
}
"""

matmul_maxpool_sum_scale = load_inline(
    name="matmul_maxpool_sum_scale",
    cpp_sources=matmul_maxpool_sum_scale_cpp_source,
    functions=["matmul_maxpool_sum_scale_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_features, out_features, kernel_size, scale_factor):
        super(ModelNew, self).__init__()
        # Initialize the linear layer and move it to the GPU
        self.matmul = nn.Linear(in_features, out_features).cuda()
        self.kernel_size = kernel_size
        self.scale_factor = scale_factor
        # Store the weights and bias tensors for the HIP kernel
        self.matmul_weights = self.matmul.weight
        self.matmul_bias = self.matmul.bias

    def forward(self, x):
        # Ensure the input tensor is on the GPU before processing
        if not x.is_cuda:
            x = x.cuda()

        # Call the custom HIP kernel for matmul, maxpool, sum, and scale
        # The kernel expects matmul_weights, matmul_bias, input, kernel_size, and scale_factor
        return matmul_maxpool_sum_scale.matmul_maxpool_sum_scale_hip(
            self.matmul_weights,
            self.matmul_bias,
            x,
            self.kernel_size,
            self.scale_factor
        )