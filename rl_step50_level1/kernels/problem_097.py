import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

scaled_dot_product_attention_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For sqrtf

// Define a block size for the kernel. A common good size for many AMD GPUs.
#define SDPA_BLOCK_SIZE 256

__global__ void scaled_dot_product_attention_kernel(
    const float* Q_ptr,
    const float* K_ptr,
    const float* V_ptr,
    float* out_ptr,
    int batch_size,
    int num_heads,
    int sequence_length,
    int embedding_dimension) {

    // Calculate the global index for the current output element.
    // Each thread processes one element of the output tensor.
    int total_output_elements = batch_size * num_heads * sequence_length * embedding_dimension;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < total_output_elements) {
        // Decompose the linear index 'idx' into its multi-dimensional components.
        // These components correspond to the dimensions of the output tensor.
        int w_out = idx % embedding_dimension; // Word index for the output embedding
        int t_out = (idx / embedding_dimension) % sequence_length; // Time index for the output sequence
        int h_out = (idx / (embedding_dimension * sequence_length)) % num_heads; // Head index
        int b_out = idx / (embedding_dimension * sequence_length * num_heads); // Batch index

        // Initialize the sum for the current output element.
        float sum_val = 0.0f;

        // Calculate the scaling factor for the dot product.
        // This is typically 1/sqrt(d_k), where d_k is the embedding dimension.
        // PyTorch's scaled_dot_product_attention uses 1/sqrt(embedding_dimension).
        float scale_factor = 1.0f / sqrtf(static_cast<float>(embedding_dimension));

        // Calculate the pointer offset for the current head, batch, and output time step.
        // This offset is used to access the correct slice of the tensor for the current attention head.
        int head_batch_time_offset = b_out * num_heads * sequence_length * embedding_dimension +
                                     h_out * sequence_length * embedding_dimension +
                                     t_out * embedding_dimension;

        // Iterate over the input sequence length to compute the dot product.
        // For each time step 't_in' in the input sequence:
        for (int t_in = 0; t_in < sequence_length; ++t_in) {
            // Calculate the dot product between the query vector (Q) and the key vector (K).
            // The query vector is Q[b_out, h_out, t_out, :].
            // The key vector is K[b_out, h_out, t_in, :].
            float dot_product = 0.0f;
            for (int w = 0; w < embedding_dimension; ++w) {
                dot_product += Q_ptr[head_batch_time_offset + w] * K_ptr[head_batch_time_offset + w];
            }

            // Apply the scaling factor to the dot product.
            float scaled_dot_product = dot_product * scale_factor;

            // Softmax denominator calculation (sum of exponentials).
            // This is part of the denominator for the softmax function.
            // It accumulates exp(scaled_dot_product) for all 't_in'.
            sum_val += expf(scaled_dot_product);
        }

        // Softmax numerator calculation.
        // This calculates the softmax probability for the current 't_out' and 't_in' pair.
        // It uses the previously computed sum_val in the denominator.
        float softmax_denominator = sum_val;

        // Reset sum_val for the next accumulation (numerator).
        sum_val = 0.0f;

        // Iterate over the input sequence length again to compute the weighted sum.
        for (int t_in = 0; t_in < sequence_length; ++t_in) {
            // Calculate the dot product (as before).
            float dot_product = 0.0f;
            for (int w = 0; w < embedding_dimension; ++w) {
                dot_product += Q_ptr[head_batch_time_offset + w] * K_ptr[head_batch_time_offset + w];
            }
            float scaled_dot_product = dot_product * scale_factor;

            // Softmax numerator calculation.
            // This is exp(scaled_dot_product) / softmax_denominator.
            float softmax_numerator = expf(scaled_dot_product) / softmax_denominator;

            // Accumulate the value vector (V) weighted by the softmax probability.
            // The value vector is V[b_out, h_out, t_in, :].
            for (int w = 0; w < embedding_dimension; ++w) {
                sum_val += softmax_numerator * V_ptr[head_batch_time_offset + w];
            }
        }

        // Store the final accumulated value for the current output element.
        out_ptr[idx] = sum_val;
    }
}

// PyTorch wrapper function that launches the HIP kernel.
torch::Tensor scaled_dot_product_attention_hip(
    torch::Tensor Q,
    torch::Tensor K,
    torch::Tensor V) {

    // Ensure tensors are on the CUDA device and are contiguous.
    // Contiguous memory layout is crucial for correct pointer arithmetic in the kernel.
    Q = Q.contiguous().cuda();
    K = K.contiguous().cuda();
    V = V.contiguous().cuda();

    // Get dimensions from the input tensors.
    // These dimensions are assumed to be consistent with the PyTorch API for scaled_dot_product_attention.
    int batch_size = Q.size(0);
    int num_heads = Q.size(1);
    int sequence_length = Q.size(2);
    int embedding_dimension = Q.size(3);

    // Create an empty output tensor on the CUDA device with the same shape and data type as the input 'Q'.
    auto out = torch::empty_like(Q);

    // Calculate the total number of elements in the output tensor.
    int total_output_elements = batch_size * num_heads * sequence_length * embedding_dimension;

    // Define the block size for the kernel launch.
    // A common good size for many AMD GPUs is 256.
    const int block_size = SDPA_BLOCK_SIZE;

    // Calculate the number of blocks needed to cover all output elements.
    int num_blocks = (total_output_elements + block_size - 1) / block_size;

    // Launch the HIP kernel.
    // The kernel is launched with 'num_blocks' blocks, each containing 'block_size' threads.
    // The kernel arguments are pointers to the tensor data and the dimensions.
    scaled_dot_product_attention_kernel<<<num_blocks, block_size>>>(
        Q.data_ptr<float>(),
        K.data_ptr<float>(),
        V.data_ptr<float>(),
        out.data_ptr<float>(),
        batch_size,
        num_heads,
        sequence_length,
        embedding_dimension
    );

    return out;
}
"""

# Load the HIP kernel and its Python wrapper function.
scaled_dot_product_attention = load_inline(
    name="scaled_dot_product_attention",
    cpp_sources=scaled_dot_product_attention_cpp_source,
    functions=["scaled_dot_product_attention_hip"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scaled_dot_product_attention = scaled_dot_product_attention

    def forward(self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
        return self.scaled_dot_product_attention.scaled_dot_product_attention_hip(Q, K, V)