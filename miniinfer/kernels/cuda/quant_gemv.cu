#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cstdint>

// 每个 Block 包含 4 个 Warp
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;

// 模拟 FP16 反量化的舍入行为
__device__ __forceinline__
float dequant(int q, float scale) {
    return __half2float(
        __float2half_rn(q * scale)
    );
}

template<int BITS>
__global__ void quant_gemv_kernel(
    const half* x,
    const void* qweight,
    const half* scales,
    const half* bias,
    half* output,
    int64_t K,
    int64_t N,
    int group_size,
    int64_t groups
) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    // 一个 Warp 负责一个输出通道
    int64_t row =
        (int64_t)blockIdx.x * WARPS + warp;

    if (row >= N)
        return;

    float sum = 0.0f;

    if constexpr (BITS == 4) {

        const uint8_t* q =
            static_cast<const uint8_t*>(qweight);

        int64_t row_stride =
            groups * group_size / 2;

        // 每次读取一个字节，解包两个 INT4
        for (int64_t p = lane;
             p < (K + 1) / 2;
             p += 32) {

            uint8_t packed =
                q[row * row_stride + p];

            int q0 = (packed & 0x0F) - 8;
            int q1 = (packed >> 4) - 8;

            int64_t k = p * 2;

            float s = __half2float(
                scales[row * groups
                       + k / group_size]
            );

            sum = fmaf(
                __half2float(x[k]),
                dequant(q0, s),
                sum
            );

            if (k + 1 < K) {
                sum = fmaf(
                    __half2float(x[k + 1]),
                    dequant(q1, s),
                    sum
                );
            }
        }

    } else {

        const int8_t* q =
            static_cast<const int8_t*>(qweight);

        int64_t row_stride =
            groups * group_size;

        for (int64_t k = lane; k < K; k += 32) {

            float s = __half2float(
                scales[row * groups
                       + k / group_size]
            );

            float w = dequant(
                q[row * row_stride + k], s
            );

            sum = fmaf(
                __half2float(x[k]), w, sum
            );
        }
    }

    // Warp Shuffle 归约
    for (int offset = 16;
         offset > 0; offset >>= 1) {

        sum += __shfl_down_sync(
            0xffffffff, sum, offset
        );
    }

    if (lane == 0) {
        if (bias != nullptr)
            sum += __half2float(bias[row]);

        output[row] = __float2half_rn(sum);
    }
}

torch::Tensor quant_gemv(
    torch::Tensor x,
    torch::Tensor q,
    torch::Tensor scale,
    torch::Tensor bias,
    bool has_bias,
    int bits,
    int group_size
) {
    TORCH_CHECK(bits == 4 || bits == 8,
                "Expected INT4 or INT8");

    TORCH_CHECK(group_size > 0 &&
                group_size % 2 == 0,
                "Invalid group size");

    TORCH_CHECK(x.is_cuda() &&
                x.scalar_type() == torch::kFloat16 &&
                x.is_contiguous() && x.dim() >= 1,
                "Expected contiguous CUDA FP16 input");

    TORCH_CHECK(q.device() == x.device() &&
                scale.device() == x.device(),
                "Device mismatch");

    TORCH_CHECK(q.is_contiguous() &&
                scale.is_contiguous(),
                "Contiguous weights required");

    TORCH_CHECK(scale.scalar_type() == torch::kFloat16,
                "FP16 scales required");

    TORCH_CHECK(
        q.scalar_type() ==
        (bits == 4 ? torch::kUInt8 : torch::kInt8),
        "Invalid quantized weight dtype"
    );

    int64_t K = x.size(-1);

    TORCH_CHECK(K > 0 && x.numel() == K,
                "Only single-token GEMV supported");

    TORCH_CHECK(q.dim() == 3,
                "Invalid weight dimensions");

    int64_t N = q.size(0);
    int64_t groups = (K + group_size - 1) / group_size;

    TORCH_CHECK(N > 0 &&
                q.size(1) == groups &&
                q.size(2) ==
                    (bits == 4 ? group_size / 2 : group_size),
                "Invalid weight shape");

    TORCH_CHECK(scale.dim() == 3 &&
                scale.size(0) == N &&
                scale.size(1) == groups &&
                scale.size(2) == 1,
                "Invalid scale shape");

    if (has_bias) {
        TORCH_CHECK(
            bias.device() == x.device() &&
            bias.scalar_type() == torch::kFloat16 &&
            bias.is_contiguous() &&
            bias.numel() == N,
            "Invalid bias"
        );
    }

    c10::cuda::CUDAGuard guard(x.device());

    auto shape = x.sizes().vec();
    shape.back() = N;
    auto out = torch::empty(shape, x.options());

    auto xp = reinterpret_cast<const half*>(
        x.data_ptr<at::Half>()
    );

    auto sp = reinterpret_cast<const half*>(
        scale.data_ptr<at::Half>()
    );

    const half* bp = has_bias
        ? reinterpret_cast<const half*>(
            bias.data_ptr<at::Half>())
        : nullptr;

    auto yp = reinterpret_cast<half*>(
        out.data_ptr<at::Half>()
    );

    int blocks = (N + WARPS - 1) / WARPS;

    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream();

    if (bits == 4) {
        quant_gemv_kernel<4>
            <<<blocks, THREADS, 0, stream>>>(
                xp, q.data_ptr(), sp, bp, yp,
                K, N, group_size, groups
            );
    } else {
        quant_gemv_kernel<8>
            <<<blocks, THREADS, 0, stream>>>(
                xp, q.data_ptr(), sp, bp, yp,
                K, N, group_size, groups
            );
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
