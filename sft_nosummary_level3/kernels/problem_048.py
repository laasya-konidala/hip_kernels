	•	The code block must be formatted as markdown code.
```python
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline
from einops import rearrange

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

segsum_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cmath> // For expf

__global__ void segsum_kernel(const float* x, float* out, int T) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < T * T) {
        int i = idx / T;
        int j = idx % T;
        if (i >= j) {
            float val = 0.0f;
            for (int k = j; k <= i; ++k) {
                val += x[k];
            }
            out[i * T + j] = val;
        } else {
            out[i * T + j] = -INFINITY;
        }
    }
}

torch::Tensor segsum_hip(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda(), "Input tensor must be on GPU");
    TORCH_CHECK(x.is_contiguous(), "Input tensor must be contiguous");
    TORCH_CHECK(x.dtype() == torch::kFloat32, "Input tensor must be float32");

    int T = x.size(-1);
    auto out = torch::empty({T, T}, x.options());

    const int block_size = 256;
    const int num_blocks = (T * T + block_size - 1) / block_size;

    segsum_kernel<<<num_blocks, block_size>>>(x.data_ptr<float>(), out.data_ptr<float>(), T);

    return out;
}
"""

segsum = load_inline(
    name="segsum",
    cpp_sources=segsum_cpp_source,
    functions=["segsum_hip"],
    verbose=True,
)

einsum_cublas_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>
#include <cublas_v2.h>
#include <string>

// Helper function to convert PyTorch data type to CUBLAS data type
cublasDataType_t to_cublas_datatype(torch::ScalarType scalar_type) {
    switch (scalar_type) {
        case torch::kFloat32:
            return CUBLAS_DATA_FLOAT;
        default:
            throw std::runtime_error("Unsupported data type for CUBLAS");
    }
}

// C++ wrapper for cublasGemmEx
void cublas_gemm_ex(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                    int m, int n, int k, const void* alpha, const void* A, cudaDataType_t Atype,
                    int lda, const void* B, cudaDataType_t Btype, int ldb, const void* beta,
                    void* C, cudaDataType_t Ctype, int ldc, cudaDataType_t computeType,
                    cublasGemmAlgo_t algo) {
    cublasStatus_t status = cublasGemmEx(handle, transa, transb, m, n, k, alpha, A, Atype, lda, B, Btype, ldb,
                                         beta, C, Ctype, ldc, computeType, algo);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasGemmEx failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmul
void cublas_lt_matmul(cublasLtHandle_t handle, const cublasLtMatmulDesc_t* matmul_desc,
                      const void* alpha, const void* A, const void* B, const void* beta, void* C,
                      const void* D, const cublasLtMatmulHeuristicResult_t* heuristic_result) {
    cublasStatus_t status = cublasLtMatmul(handle, matmul_desc, alpha, A, B, beta, C, D, heuristic_result);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmul failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulAlgoGetHeuristic
int cublas_lt_matmul_algo_get_heuristic(cublasLtHandle_t handle, const cublasLtMatmulDesc_t* matmul_desc,
                                         const cublasLtMatrixLayout_t* Adesc, const cublasLtMatrixLayout_t* Bdesc,
                                         const cublasLtMatrixLayout_t* Cdesc, const cublasLtMatrixLayout_t* Ddesc,
                                         int requested_algo_count, cublasLtMatmulHeuristicResult_t* heuristic_results) {
    int returned_algo_count;
    cublasStatus_t status = cublasLtMatmulAlgoGetHeuristic(handle, matmul_desc, Adesc, Bdesc, Cdesc, Ddesc,
                                                          requested_algo_count, heuristic_results, &returned_algo_count);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulAlgoGetHeuristic failed: " + std::to_string(status));
    }
    return returned_algo_count;
}

// C++ wrapper for cublasLtMatmulDescCreate
void cublas_lt_matmul_desc_create(cublasLtMatmulDesc_t* matmul_desc) {
    cublasStatus_t status = cublasLtMatmulDescCreate(matmul_desc, CUBLAS_COMPUTE_32F, CUBLAS_DATATYPE_FLOAT);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulDescCreate failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulDescDestroy
void cublas_lt_matmul_desc_destroy(cublasLtMatmulDesc_t matmul_desc) {
    cublasStatus_t status = cublasLtMatmulDescDestroy(matmul_desc);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulDescDestroy failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatrixLayoutCreate
void cublas_lt_matrix_layout_create(cublasLtMatrixLayout_t* layout, cudaDataType_t type, int m, int n, int ld) {
    cublasStatus_t status = cublasLtMatrixLayoutCreate(layout, type, m, n, ld);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatrixLayoutCreate failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatrixLayoutDestroy
void cublas_lt_matrix_layout_destroy(cublasLtMatrixLayout_t layout) {
    cublasStatus_t status = cublasLtMatrixLayoutDestroy(layout);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatrixLayoutDestroy failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatrixLayoutSetAttribute
void cublas_lt_matrix_layout_set_attribute(cublasLtMatrixLayout_t layout, cublasLtMatrixLayoutAttribute_t attr,
                                            const void* value, size_t size) {
    cublasStatus_t status = cublasLtMatrixLayoutSetAttribute(layout, attr, value, size);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatrixLayoutSetAttribute failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulPreferenceCreate
void cublas_lt_matmul_preference_create(cublasLtMatmulPreference_t* preference) {
    cublasStatus_t status = cublasLtMatmulPreferenceCreate(preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulPreferenceCreate failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulPreferenceDestroy
void cublas_lt_matmul_preference_destroy(cublasLtMatmulPreference_t preference) {
    cublasStatus_t status = cublasLtMatmulPreferenceDestroy(preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulPreferenceDestroy failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulPreferenceSetAttribute
void cublas_lt_matmul_preference_set_attribute(cublasLtMatmulPreference_t preference,
                                                cublasLtMatmulPreferenceAttribute_t attr,
                                                const void* value, size_t size) {
    cublasStatus_t status = cublasLtMatmulPreferenceSetAttribute(preference, attr, value, size);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulPreferenceSetAttribute failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulPreferenceGetAttribute
void cublas_lt_matmul_preference_get_attribute(cublasLtMatmulPreference_t preference,
                                                cublasLtMatmulPreferenceAttribute_t attr,
                                                void* value, size_t size, size_t* returned_size) {
    cublasStatus_t status = cublasLtMatmulPreferenceGetAttribute(preference, attr, value, size, returned_size);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulPreferenceGetAttribute failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulHeuristicResultDestroy
void cublas_lt_matmul_heuristic_result_destroy(cublasLtMatmulHeuristicResult_t heuristic_result) {
    cublasStatus_t status = cublasLtMatmulHeuristicResultDestroy(heuristic_result);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulHeuristicResultDestroy failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulHeuristicResultGetAttribute
void cublas_lt_matmul_heuristic_result_get_attribute(cublasLtMatmulHeuristicResult_t heuristic_result,
                                                     cublasLtMatmulHeuristicResultAttribute_t attr,
                                                     void* value, size_t size) {
    cublasStatus_t status = cublasLtMatmulHeuristicResultGetAttribute(heuristic_result, attr, value, size);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulHeuristicResultGetAttribute failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulHeuristic
int cublas_lt_matmul_heuristic(cublasLtHandle_t handle, const cublasLtMatmulDesc_t* matmul_desc,
                                const cublasLtMatrixLayout_t* Adesc, const cublasLtMatrixLayout_t* Bdesc,
                                const cublasLtMatrixLayout_t* Cdesc, const cublasLtMatrixLayout_t* Ddesc,
                                cublasLtMatmulHeuristicResult_t* heuristic_results, int requested_algo_count) {
    int returned_algo_count;
    cublasStatus_t status = cublasLtMatmulHeuristic(handle, matmul_desc, Adesc, Bdesc, Cdesc, Ddesc,
                                                    heuristic_results, requested_algo_count, &returned_algo_count);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulHeuristic failed: " + std::to_string(status));
    }
    return returned_algo_count;
}

// C++ wrapper for cublasLtMatmulPreferenceCreate
void cublas_lt_matmul_preference_create(cublasLtMatmulPreference_t* preference) {
    cublasStatus_t status = cublasLtMatmulPreferenceCreate(preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulPreferenceCreate failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulPreferenceDestroy
void cublas_lt_matmul_preference_destroy(cublasLtMatmulPreference_t preference) {
    cublasStatus_t status = cublasLtMatmulPreferenceDestroy(preference);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulPreferenceDestroy failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulPreferenceSetAttribute
void cublas_lt_matmul_preference_set_attribute(cublasLtMatmulPreference_t preference,
                                                cublasLtMatmulPreferenceAttribute_t attr,
                                                const void* value, size_t size) {
    cublasStatus_t status = cublasLtMatmulPreferenceSetAttribute(preference, attr, value, size);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulPreferenceSetAttribute failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulPreferenceGetAttribute
void cublas_lt_matmul_preference_get_attribute(cublasLtMatmulPreference_t preference,
                                                cublasLtMatmulPreferenceAttribute_t attr,
                                                void* value, size_t size, size_t* returned_size) {
    cublasStatus_t status = cublasLtMatmulPreferenceGetAttribute(preference, attr, value, size, returned_size);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulPreferenceGetAttribute failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulHeuristicResultDestroy
void cublas_lt_matmul_heuristic_result_destroy(cublasLtMatmulHeuristicResult_t heuristic_result) {
    cublasStatus_t status = cublasLtMatmulHeuristicResultDestroy(heuristic_result);
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error("cublasLtMatmulHeuristicResultDestroy failed: " + std::to_string(status));
    }
}

// C++ wrapper for cublasLtMatmulHeuristicResultGetAttribute
void cublas_lt_matmul_heuristic_result_get_attribute(cublasLtMatmulHeuristicResult_t heuristic_result,
