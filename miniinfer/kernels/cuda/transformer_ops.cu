#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <climits>
#include <cmath>

namespace {

constexpr int T = 256;

// 通用 Warp 归约：支持求和与最大值
template<bool MAX>
__device__ __forceinline__ float combine(float a, float b) {
    return MAX ? fmaxf(a, b) : a + b;
}

template<bool MAX>
__device__ __forceinline__ float warp_reduce(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v = combine<MAX>(
            v, __shfl_down_sync(0xffffffff, v, offset)
        );
    return v;
}

template<bool MAX>
__device__ float block_reduce(float v, float* shared) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    v = warp_reduce<MAX>(v);

    if (lane == 0)
        shared[warp] = v;

    __syncthreads();

    if (warp == 0) {
        v = lane < T / 32
            ? shared[lane]
            : (MAX ? -INFINITY : 0.0f);

        v = warp_reduce<MAX>(v);

        if (lane == 0)
            shared[0] = v;
    }

    __syncthreads();
    return shared[0];
}

// ================= Reduce V2 =================

__global__ void reduce_v2_kernel(
    const float* x, float* out, int64_t n
) {
    __shared__ float shared[T / 32];

    int64_t i = (int64_t)blockIdx.x * blockDim.x
                + threadIdx.x;

    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    float sum = 0.0f;

    for (; i < n; i += stride)
        sum += x[i];

    sum = block_reduce<false>(sum, shared);

    if (threadIdx.x == 0)
        out[blockIdx.x] = sum;
}

// ================= Softmax =================

__global__ void softmax_kernel(
    const float* x, float* y, int64_t cols
) {
    __shared__ float shared_max[T / 32];
    __shared__ float shared_sum[T / 32];

    int64_t base = (int64_t)blockIdx.x * cols;
    int tid = threadIdx.x;

    // 1. 计算最大值
    float vmax = -INFINITY;

    for (int64_t i = tid; i < cols; i += T)
        vmax = fmaxf(vmax, x[base + i]);

    vmax = block_reduce<true>(vmax, shared_max);

    // 2. 计算指数和
    float sum = 0.0f;

    for (int64_t i = tid; i < cols; i += T)
        sum += expf(x[base + i] - vmax);

    sum = block_reduce<false>(sum, shared_sum);

    // 3. 归一化
    for (int64_t i = tid; i < cols; i += T)
        y[base + i] = expf(x[base + i] - vmax) / sum;
}

// ================= RMSNorm =================

__global__ void rmsnorm_kernel(
    const float* x,
    const float* weight,
    float* y,
    int64_t cols,
    float eps
) {
    __shared__ float shared[T / 32];

    int64_t base = (int64_t)blockIdx.x * cols;
    int tid = threadIdx.x;

    float sum = 0.0f;

    for (int64_t i = tid; i < cols; i += T) {
        float v = x[base + i];
        sum += v * v;
    }

    sum = block_reduce<false>(sum, shared);

    float inv_rms = rsqrtf(sum / cols + eps);

    for (int64_t i = tid; i < cols; i += T)
        y[base + i] =
            x[base + i] * inv_rms * weight[i];
}

// 输入检查
void check_input(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "CUDA tensor required");
    TORCH_CHECK(x.scalar_type() == torch::kFloat32,
                "FP32 required");
    TORCH_CHECK(x.is_contiguous(),
                "Contiguous tensor required");
    TORCH_CHECK(x.numel() > 0, "Empty tensor");
}

} // namespace

// ================= Python 接口 =================

torch::Tensor reduce_sum_v2(torch::Tensor x) {
    check_input(x);
    c10::cuda::CUDAGuard guard(x.device());

    int64_t n = x.numel();

    int blocks = std::min<int64_t>(
        (n + T - 1) / T, 4096
    );

    auto partial = torch::empty({blocks}, x.options());
    auto out = torch::empty({1}, x.options());

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    reduce_v2_kernel<<<blocks, T, 0, stream>>>(
        x.data_ptr<float>(),
        partial.data_ptr<float>(), n
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    reduce_v2_kernel<<<1, T, 0, stream>>>(
        partial.data_ptr<float>(),
        out.data_ptr<float>(), blocks
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor cuda_softmax(torch::Tensor x) {
    check_input(x);
    TORCH_CHECK(x.dim() >= 1, "Invalid shape");

    c10::cuda::CUDAGuard guard(x.device());

    int64_t cols = x.size(-1);
    int64_t rows = x.numel() / cols;

    TORCH_CHECK(rows <= INT_MAX, "Too many rows");

    auto y = torch::empty_like(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    softmax_kernel<<<rows, T, 0, stream>>>(
        x.data_ptr<float>(),
        y.data_ptr<float>(), cols
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor cuda_rmsnorm(
    torch::Tensor x, torch::Tensor weight, double eps
) {
    check_input(x);
    check_input(weight);

    TORCH_CHECK(x.dim() >= 1, "Invalid shape");
    TORCH_CHECK(x.device() == weight.device(),
                "Device mismatch");
    TORCH_CHECK(weight.dim() == 1 &&
                weight.numel() == x.size(-1),
                "Invalid weight shape");
    TORCH_CHECK(eps > 0, "Invalid epsilon");

    c10::cuda::CUDAGuard guard(x.device());

    int64_t cols = x.size(-1);
    int64_t rows = x.numel() / cols;

    TORCH_CHECK(rows <= INT_MAX, "Too many rows");

    auto y = torch::empty_like(x);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    rmsnorm_kernel<<<rows, T, 0, stream>>>(
        x.data_ptr<float>(),
        weight.data_ptr<float>(),
        y.data_ptr<float>(), cols, (float)eps
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
