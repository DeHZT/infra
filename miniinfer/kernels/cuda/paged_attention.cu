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
constexpr int WARPS = THREADS / 32;
constexpr int HEAD_DIM = 64;


// ========================================
// Warp Reduction
// ========================================

template <bool IS_MAX>
__device__ __forceinline__
float warp_reduce(float value) {

    for (int offset = 16; offset > 0; offset >>= 1) {

        float other = __shfl_down_sync(
            0xffffffff,
            value,
            offset
        );

        if (IS_MAX) {
            value = fmaxf(value, other);
        } else {
            value += other;
        }
    }

    return value;
}


// ========================================
// Block Reduction
// ========================================

template <bool IS_MAX>
__device__ __forceinline__
float block_reduce(
    float value,
    float* scratch
) {

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;

    value = warp_reduce<IS_MAX>(value);

    if (lane == 0) {
        scratch[warp] = value;
    }

    __syncthreads();

    if (warp == 0) {

        float result = IS_MAX ? -INFINITY : 0.0f;

        if (lane < WARPS) {
            result = scratch[lane];
        }

        result = warp_reduce<IS_MAX>(result);

        if (lane == 0) {
            scratch[0] = result;
        }
    }

    __syncthreads();

    float result = scratch[0];

    __syncthreads();

    return result;
}


// ========================================
// PagedAttention Decode Kernel
// ========================================

__global__
void paged_attention_kernel(
    const half* __restrict__ query,
    const half* __restrict__ key_cache,
    const half* __restrict__ value_cache,
    const int32_t* __restrict__ block_table,
    half* __restrict__ output,
    int seq_len,
    int num_blocks,
    int block_size,
    int num_q_heads,
    int num_kv_heads
) {

    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;

    int q_head = blockIdx.x;

    int groups = num_q_heads / num_kv_heads;

    // Native GQA:
    // Query head directly maps to KV head.

    int kv_head = q_head / groups;

    const half* q = query + q_head * HEAD_DIM;

    extern __shared__ float scores[];

    __shared__ float scratch[WARPS];

    __shared__ float partial[THREADS];

    constexpr float scale = 0.125f;  // 1 / sqrt(64)

    // ====================================
    // 1. QK Dot Product
    // ====================================

    float q0 = __half2float(q[lane]);

    float q1 = __half2float(q[lane + 32]);

    // Each warp processes one token at a time.

    for (
        int token = warp;
        token < seq_len;
        token += WARPS
    ) {

        int logical_block = token / block_size;

        int block_offset = token % block_size;

        int physical_block = block_table[
            logical_block
        ];

        // Guard against invalid physical indices.

        if (
            physical_block < 0 ||
            physical_block >= num_blocks
        ) {

            if (lane == 0) {
                scores[token] = -INFINITY;
            }

            continue;
        }

        int64_t base = (
            (
                (
                    (int64_t)physical_block
                    * block_size
                    + block_offset
                )
                * num_kv_heads
                + kv_head
            )
            * HEAD_DIM
        );

        float k0 = __half2float(
            key_cache[base + lane]
        );

        float k1 = __half2float(
            key_cache[base + lane + 32]
        );

        float dot = q0 * k0 + q1 * k1;

        dot = warp_reduce<false>(dot);

        if (lane == 0) {
            scores[token] = dot * scale;
        }
    }

    __syncthreads();

    // ====================================
    // 2. Numerically Stable Softmax
    // ====================================

    float local_max = -INFINITY;

    for (
        int token = tid;
        token < seq_len;
        token += THREADS
    ) {

        local_max = fmaxf(
            local_max,
            scores[token]
        );
    }

    float global_max = block_reduce<true>(
        local_max,
        scratch
    );

    float local_sum = 0.0f;

    for (
        int token = tid;
        token < seq_len;
        token += THREADS
    ) {

        float exp_value = isfinite(global_max)
            ? expf(scores[token] - global_max)
            : 0.0f;

        scores[token] = exp_value;

        local_sum += exp_value;
    }

    float global_sum = block_reduce<false>(
        local_sum,
        scratch
    );

    float inv_sum = global_sum > 0.0f
        ? 1.0f / global_sum
        : 0.0f;

    // ====================================
    // 3. Weighted Value Sum
    // ====================================

    // 128 threads:
    // 2 groups x 64 head dimensions.

    int dim = tid % HEAD_DIM;

    int group = tid / HEAD_DIM;

    float accumulator = 0.0f;

    for (
        int token = group;
        token < seq_len;
        token += THREADS / HEAD_DIM
    ) {

        int logical_block = token / block_size;

        int block_offset = token % block_size;

        int physical_block = block_table[
            logical_block
        ];

        if (
            physical_block < 0 ||
            physical_block >= num_blocks
        ) {
            continue;
        }

        int64_t base = (
            (
                (
                    (int64_t)physical_block
                    * block_size
                    + block_offset
                )
                * num_kv_heads
                + kv_head
            )
            * HEAD_DIM
        );

        float value = __half2float(
            value_cache[base + dim]
        );

        float weight = scores[token] * inv_sum;

        accumulator = fmaf(
            weight,
            value,
            accumulator
        );
    }

    partial[tid] = accumulator;

    __syncthreads();

    if (tid < HEAD_DIM) {

        float result = (
            partial[tid]
            + partial[tid + HEAD_DIM]
        );

        output[
            q_head * HEAD_DIM + tid
        ] = __float2half_rn(result);
    }
}


// ========================================
// PyTorch CUDA Interface
// ========================================

torch::Tensor paged_attention(
    torch::Tensor query,
    torch::Tensor key_cache,
    torch::Tensor value_cache,
    torch::Tensor block_table,
    int64_t seq_len
) {

    TORCH_CHECK(
        query.is_cuda() &&
        key_cache.is_cuda() &&
        value_cache.is_cuda() &&
        block_table.is_cuda(),
        "All tensors must be CUDA tensors"
    );

    TORCH_CHECK(
        query.device() == key_cache.device() &&
        query.device() == value_cache.device() &&
        query.device() == block_table.device(),
        "All tensors must use the same device"
    );

    TORCH_CHECK(
        query.scalar_type() == at::kHalf &&
        key_cache.scalar_type() == at::kHalf &&
        value_cache.scalar_type() == at::kHalf,
        "Only FP16 is supported"
    );

    TORCH_CHECK(
        block_table.scalar_type() == at::kInt,
        "Block table must be int32"
    );

    TORCH_CHECK(
        query.is_contiguous() &&
        key_cache.is_contiguous() &&
        value_cache.is_contiguous() &&
        block_table.is_contiguous(),
        "All tensors must be contiguous"
    );

    TORCH_CHECK(
        query.dim() == 4 &&
        query.size(0) == 1 &&
        query.size(2) == 1 &&
        query.size(3) == HEAD_DIM,
        "Query must have shape [1, H, 1, 64]"
    );

    TORCH_CHECK(
        key_cache.dim() == 4 &&
        key_cache.sizes() == value_cache.sizes() &&
        key_cache.size(3) == HEAD_DIM,
        "Cache must have shape [blocks, block_size, Hkv, 64]"
    );

    TORCH_CHECK(
        block_table.dim() == 1,
        "Block table must be one-dimensional"
    );

    TORCH_CHECK(
        seq_len > 0 && seq_len <= 8192,
        "Supported sequence length is 1 to 8192"
    );

    int num_q_heads = query.size(1);

    int num_blocks = key_cache.size(0);

    int block_size = key_cache.size(1);

    int num_kv_heads = key_cache.size(2);

    TORCH_CHECK(
        num_blocks > 0 &&
        block_size > 0 &&
        num_q_heads > 0 &&
        num_kv_heads > 0,
        "Invalid attention dimensions"
    );

    TORCH_CHECK(
        num_q_heads % num_kv_heads == 0,
        "Invalid GQA configuration"
    );

    TORCH_CHECK(
        block_table.numel() >=
            (seq_len + block_size - 1) / block_size,
        "Insufficient physical blocks"
    );

    c10::cuda::CUDAGuard guard(query.device());

    auto output = torch::empty_like(query);

    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream(
            query.get_device()
        );

    size_t shared_bytes =
        seq_len * sizeof(float);

    paged_attention_kernel<<<
        num_q_heads,
        THREADS,
        shared_bytes,
        stream
    >>>(
        reinterpret_cast<const half*>(
            query.data_ptr<at::Half>()
        ),
        reinterpret_cast<const half*>(
            key_cache.data_ptr<at::Half>()
        ),
        reinterpret_cast<const half*>(
            value_cache.data_ptr<at::Half>()
        ),
        block_table.data_ptr<int32_t>(),
        reinterpret_cast<half*>(
            output.data_ptr<at::Half>()
        ),
        seq_len,
        num_blocks,
        block_size,
        num_q_heads,
        num_kv_heads
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}


// ========================================
// PyBind
// ========================================

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {

    m.def(
        "paged_attention",
        &paged_attention,
        "PagedAttention CUDA Decode"
    );
}
