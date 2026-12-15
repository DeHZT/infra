#include <algorithm>
#include <cstdint>

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int kThreads = 256;
constexpr int kMaxBlocks = 4096;

// Stage 1: each block reduces a grid-stride subset of the input.
__global__ void reduce_stage1(
    const float* __restrict__ input,
    float* __restrict__ partials,
    int64_t n) {
    __shared__ float shared[kThreads];

    const int tid = threadIdx.x;
    const int64_t first = static_cast<int64_t>(blockIdx.x) * blockDim.x + tid;
    const int64_t stride = static_cast<int64_t>(blockDim.x) * gridDim.x;

    float local_sum = 0.0f;
    for (int64_t i = first; i < n; i += stride) {
        local_sum += input[i];
    }

    shared[tid] = local_sum;
    __syncthreads();

    // Tree reduction. kThreads is a power of two.
    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        partials[blockIdx.x] = shared[0];
    }
}

// Stage 2: reduce the per-block partial sums to one output value.
__global__ void reduce_stage2(
    const float* __restrict__ partials,
    float* __restrict__ output,
    int partial_count) {
    __shared__ float shared[kThreads];

    const int tid = threadIdx.x;
    float local_sum = 0.0f;

    for (int i = tid; i < partial_count; i += blockDim.x) {
        local_sum += partials[i];
    }

    shared[tid] = local_sum;
    __syncthreads();

    for (int offset = blockDim.x / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
            shared[tid] += shared[tid + offset];
        }
        __syncthreads();
    }

    if (tid == 0) {
        output[0] = shared[0];
    }
}

}  // namespace

torch::Tensor reduce_sum_cuda(torch::Tensor input) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(input.scalar_type() == torch::kFloat32,
                "this first implementation supports float32 only");
    TORCH_CHECK(input.numel() > 0, "input must not be empty");

    c10::cuda::CUDAGuard device_guard(input.device());

    // Flatten arbitrary shapes and make non-contiguous inputs contiguous.
    auto flat = input.contiguous().view({-1});
    const int64_t n = flat.numel();

    const int blocks = std::min(
        static_cast<int>((n + kThreads - 1) / kThreads),
        kMaxBlocks);

    auto partials = torch::empty({blocks}, flat.options());
    auto output = torch::empty({1}, flat.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    reduce_stage1<<<blocks, kThreads, 0, stream>>>(
        flat.data_ptr<float>(),
        partials.data_ptr<float>(),
        n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    reduce_stage2<<<1, kThreads, 0, stream>>>(
        partials.data_ptr<float>(),
        output.data_ptr<float>(),
        blocks);
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}


torch::Tensor reduce_sum_v2(torch::Tensor x);
torch::Tensor cuda_softmax(torch::Tensor x);
torch::Tensor cuda_rmsnorm(
    torch::Tensor x, torch::Tensor weight, double eps
);


torch::Tensor cuda_gemm(torch::Tensor a, torch::Tensor b);


torch::Tensor quant_gemv(
    torch::Tensor x,
    torch::Tensor q,
    torch::Tensor scale,
    torch::Tensor bias,
    bool has_bias,
    int bits,
    int group_size
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quant_gemv", &quant_gemv);

    m.def("gemm", &cuda_gemm);

    m.def("reduce_sum_v2", &reduce_sum_v2);
    m.def("softmax", &cuda_softmax);
    m.def("rmsnorm", &cuda_rmsnorm);

    m.def("reduce_sum", &reduce_sum_cuda,
          "Mini-InferenceLab two-stage FP32 CUDA reduction");
}
