#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>

constexpr int THREADS = 128;
constexpr int WARPS = 4;
constexpr int D = 64;


// ========================================
// Warp / Block Reduction
// ========================================

template <bool MAX>
__device__ __forceinline__
float warp_reduce(float x) {

    for (int offset = 16; offset > 0; offset >>= 1) {

        float y = __shfl_down_sync(
            0xffffffff, x, offset
        );

        if (MAX)
            x = fmaxf(x, y);
        else
            x += y;
    }

    return x;
}


template <bool MAX>
__device__ __forceinline__
float block_reduce(float x, float* scratch) {

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    x = warp_reduce<MAX>(x);

    if (lane == 0)
        scratch[warp] = x;

    __syncthreads();

    if (warp == 0) {

        float v = MAX ? -INFINITY : 0.0f;

        if (lane < WARPS)
            v = scratch[lane];

        v = warp_reduce<MAX>(v);

        if (lane == 0)
            scratch[0] = v;
    }

    __syncthreads();

    float result = scratch[0];

    __syncthreads();

    return result;
}


// ========================================
// Batched PagedAttention Kernel
// ========================================

__global__
void batched_attention_kernel(
    const half* __restrict__ query,
    const half* __restrict__ keys,
    const half* __restrict__ values,
    const int32_t* __restrict__ tables,
    const int32_t* __restrict__ lengths,
    half* __restrict__ output,
    int table_width,
    int num_blocks,
    int block_size,
    int num_heads,
    int num_kv_heads
) {

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;

    int head = blockIdx.x;
    int request = blockIdx.y;

    int seq_len = lengths[request];

    int kv_head = head /
        (num_heads / num_kv_heads);

    const int32_t* table =
        tables + request * table_width;

    const half* q =
        query + (request * num_heads + head) * D;

    half* out =
        output + (request * num_heads + head) * D;

    extern __shared__ float scores[];

    __shared__ float scratch[WARPS];
    __shared__ float partial[THREADS];

    float q0 = __half2float(q[lane]);
    float q1 = __half2float(q[lane + 32]);

    constexpr float scale = 0.125f;


    // ------------------------------------
    // 1. QK dot product
    // ------------------------------------

    for (
        int token = warp;
        token < seq_len;
        token += WARPS
    ) {

        int physical = table[token / block_size];
        int offset = token % block_size;

        if (physical < 0 || physical >= num_blocks) {

            if (lane == 0)
                scores[token] = -INFINITY;

            continue;
        }

        int64_t base = (
            (
                (int64_t)physical * block_size
                + offset
            ) * num_kv_heads + kv_head
        ) * D;

        float k0 = __half2float(keys[base + lane]);

        float k1 = __half2float(
            keys[base + lane + 32]
        );

        float dot = q0 * k0 + q1 * k1;

        dot = warp_reduce<false>(dot);

        if (lane == 0)
            scores[token] = dot * scale;
    }

    __syncthreads();


    // ------------------------------------
    // 2. Stable Softmax
    // ------------------------------------

    float local_max = -INFINITY;

    for (
        int i = tid;
        i < seq_len;
        i += THREADS
    ) {

        local_max = fmaxf(
            local_max, scores[i]
        );
    }

    float maximum = block_reduce<true>(
        local_max, scratch
    );

    float local_sum = 0.0f;

    for (
        int i = tid;
        i < seq_len;
        i += THREADS
    ) {

        float p = isfinite(maximum)
            ? expf(scores[i] - maximum)
            : 0.0f;

        scores[i] = p;
        local_sum += p;
    }

    float denominator = block_reduce<false>(
        local_sum, scratch
    );

    float inv_sum = denominator > 0.0f
        ? 1.0f / denominator
        : 0.0f;


    // ------------------------------------
    // 3. Weighted Value Sum
    // ------------------------------------

    int dim = tid % D;
    int group = tid / D;

    float acc = 0.0f;

    for (
        int token = group;
        token < seq_len;
        token += THREADS / D
    ) {

        int physical = table[token / block_size];
        int offset = token % block_size;

        if (physical < 0 || physical >= num_blocks)
            continue;

        int64_t base = (
            (
                (int64_t)physical * block_size
                + offset
            ) * num_kv_heads + kv_head
        ) * D;

        float v = __half2float(
            values[base + dim]
        );

        acc = fmaf(
            scores[token] * inv_sum,
            v,
            acc
        );
    }

    partial[tid] = acc;

    __syncthreads();

    if (tid < D) {

        out[tid] = __float2half_rn(
            partial[tid] + partial[tid + D]
        );
    }
}


// ========================================
// PyTorch Binding
// ========================================

torch::Tensor batched_paged_attention(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor tables,
    torch::Tensor lengths,
    int64_t max_seq_len
) {

    TORCH_CHECK(
        q.is_cuda() && k.is_cuda() &&
        v.is_cuda() && tables.is_cuda() &&
        lengths.is_cuda(),
        "CUDA tensors required"
    );

    TORCH_CHECK(
        q.device() == k.device() &&
        q.device() == v.device() &&
        q.device() == tables.device() &&
        q.device() == lengths.device(),
        "Device mismatch"
    );

    TORCH_CHECK(
        q.scalar_type() == at::kHalf &&
        k.scalar_type() == at::kHalf &&
        v.scalar_type() == at::kHalf,
        "FP16 required"
    );

    TORCH_CHECK(
        tables.scalar_type() == at::kInt &&
        lengths.scalar_type() == at::kInt,
        "Metadata must be int32"
    );

    TORCH_CHECK(
        q.is_contiguous() &&
        k.is_contiguous() &&
        v.is_contiguous() &&
        tables.is_contiguous() &&
        lengths.is_contiguous(),
        "Contiguous tensors required"
    );

    TORCH_CHECK(
        q.dim() == 4 &&
        q.size(2) == 1 &&
        q.size(3) == D,
        "Query shape must be [B,H,1,64]"
    );

    TORCH_CHECK(
        k.dim() == 4 &&
        k.sizes() == v.sizes() &&
        k.size(3) == D,
        "Invalid KV cache shape"
    );

    TORCH_CHECK(
        q.size(0) > 0 &&
        q.size(0) <= 65535 &&
        q.size(1) > 0 &&
        k.size(0) > 0 &&
        k.size(1) > 0 &&
        k.size(2) > 0,
        "Invalid dimensions"
    );

    TORCH_CHECK(
        tables.dim() == 2 &&
        tables.size(0) == q.size(0),
        "Invalid block tables"
    );

    TORCH_CHECK(
        lengths.dim() == 1 &&
        lengths.size(0) == q.size(0),
        "Invalid sequence lengths"
    );

    TORCH_CHECK(
        q.size(1) % k.size(2) == 0,
        "Invalid GQA configuration"
    );

    TORCH_CHECK(
        max_seq_len > 0 && max_seq_len <= 8192,
        "Invalid maximum sequence length"
    );

    TORCH_CHECK(
        tables.size(1) >=
        (max_seq_len + k.size(1) - 1) / k.size(1),
        "Insufficient block table width"
    );

    c10::cuda::CUDAGuard guard(q.device());

    auto output = torch::empty_like(q);

    dim3 grid(
        q.size(1),
        q.size(0)
    );

    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(q.get_device());

    batched_attention_kernel<<<
        grid,
        THREADS,
        max_seq_len * sizeof(float),
        stream
    >>>(
        reinterpret_cast<const half*>(
            q.data_ptr<at::Half>()
        ),
        reinterpret_cast<const half*>(
            k.data_ptr<at::Half>()
        ),
        reinterpret_cast<const half*>(
            v.data_ptr<at::Half>()
        ),
        tables.data_ptr<int32_t>(),
        lengths.data_ptr<int32_t>(),
        reinterpret_cast<half*>(
            output.data_ptr<at::Half>()
        ),
        tables.size(1),
        k.size(0),
        k.size(1),
        q.size(1),
        k.size(2)
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {

    m.def(
        "batched_paged_attention",
        &batched_paged_attention,
        "Batched PagedAttention CUDA"
    );
}
