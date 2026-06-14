import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.cpp_extension import load_inline

# Must include this line so PyTorch could use HIP compiler for AMD GPUs
os.environ["CXX"] = "hipcc"

resnet_basic_block_cpp_source = """
#include <hip/hip_runtime.h>
#include <torch/extension.h>

__global__ void elementwise_add_kernel(const float* a, const float* b, float* out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = a[idx] + b[idx];
    }
}

torch::Tensor elementwise_add_hip(torch::Tensor a, torch::Tensor b) {
    auto size = a.numel();
    auto out = torch::zeros_like(a);

    const int block_size = 256;
    const int num_blocks = (size + block_size - 1) / block_size;

    elementwise_add_kernel<<<num_blocks, block_size>>>(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), size);

    return out;
}

class ResNetBasicBlock : public torch::nn::Module {
public:
    int expansion = 1;
    torch::nn::Conv2d conv1;
    torch::nn::BatchNorm2d bn1;
    torch::nn::ReLU relu;
    torch::nn::Conv2d conv2;
    torch::nn::BatchNorm2d bn2;
    torch::nn::Sequential downsample;
    int stride;

    ResNetBasicBlock(int in_channels, int out_channels, int stride) {
        conv1 = torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, out_channels, 3).stride(stride).padding(1).bias(false));
        bn1 = torch::nn::BatchNorm2d(out_channels);
        relu = torch::nn::ReLU(true);
        conv2 = torch::nn::Conv2d(torch::nn::Conv2dOptions(out_channels, out_channels, 3).stride(1).padding(1).bias(false));
        bn2 = torch::nn::BatchNorm2d(out_channels);
        downsample = torch::nn::Sequential(
            torch::nn::Conv2d(torch::nn::Conv2dOptions(in_channels, out_channels * expansion, 1).stride(stride).bias(false)),
            torch::nn::BatchNorm2d(out_channels * expansion)
        );
        this->stride = stride;
    }

    torch::Tensor forward(torch::Tensor x) {
        auto identity = x;

        auto out = conv1->forward(x);
        out = bn1->forward(out);
        out = relu->forward(out);

        out = conv2->forward(out);
        out = bn2->forward(out);

        identity = downsample->forward(x);

        out = elementwise_add_hip(out, identity);
        out = relu->forward(out);

        return out;
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("elementwise_add_hip", &elementwise_add_hip, "Element-wise addition (HIP)");
    py::class_<ResNetBasicBlock, torch::nn::Module>(m, "ResNetBasicBlock")
        .def(py::init<int, int, int>())
        .def("forward", &ResNetBasicBlock::forward);
}
"""

resnet_basic_block = load_inline(
    name="resnet_basic_block",
    cpp_sources=resnet_basic_block_cpp_source,
    functions=["elementwise_add_hip"],
    modules=["ResNetBasicBlock"],
    verbose=True,
)

class ModelNew(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ModelNew, self).__init__()
        self.resnet_basic_block = resnet_basic_block.ResNetBasicBlock(in_channels, out_channels, stride)
        self.elementwise_add = resnet_basic_block

    def forward(self, x):
        return self.resnet_basic_block.forward(x)