#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

constexpr int TILE = 16;

__global__ void gemm_kernel(
    const float* A,
    const float* B,
    float* C,
    int64_t M,
    int64_t N,
    int64_t K
) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int64_t row = (int64_t)blockIdx.y * TILE + ty;
    int64_t col = (int64_t)blockIdx.x * TILE + tx;

    float sum = 0.0f;

    for (int64_t k = 0; k < K; k += TILE) {

        // Global Memory -> Shared Memory
        As[ty][tx] =
            row < M && k + tx < K
            ? A[row * K + k + tx]
            : 0.0f;

        Bs[ty][tx] =
            k + ty < K && col < N
            ? B[(k + ty) * N + col]
            : 0.0f;

        __syncthreads();

        // Tile 内矩阵乘法
        #pragma unroll
        for (int i = 0; i < TILE; i++) {
            sum = fmaf(As[ty][i], Bs[i][tx], sum);
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = sum;
    }
}

torch::Tensor cuda_gemm(
    torch::Tensor a,
    torch::Tensor b
) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(),
                "CUDA tensors required");

    TORCH_CHECK(a.device() == b.device(),
                "Device mismatch");

    TORCH_CHECK(a.dim() == 2 && b.dim() == 2,
                "Expected 2D tensors");

    TORCH_CHECK(a.scalar_type() == torch::kFloat32 &&
                b.scalar_type() == torch::kFloat32,
                "FP32 required");

    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(),
                "Contiguous tensors required");

    TORCH_CHECK(a.size(1) == b.size(0),
                "Shape mismatch");

    c10::cuda::CUDAGuard guard(a.device());

    int64_t M = a.size(0);
    int64_t K = a.size(1);
    int64_t N = b.size(1);

    TORCH_CHECK(M > 0 && N > 0 && K > 0,
                "Empty matrices are unsupported");

    TORCH_CHECK((M + TILE - 1) / TILE <= 65535,
                "Too many rows");

    auto c = torch::empty({M, N}, a.options());

    dim3 block(TILE, TILE);
    dim3 grid(
        (N + TILE - 1) / TILE,
        (M + TILE - 1) / TILE
    );

    gemm_kernel<<<
        grid, block, 0,
        at::cuda::getCurrentCUDAStream()
    >>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        M, N, K
    );

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return c;
}
