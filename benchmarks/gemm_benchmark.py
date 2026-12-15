import torch
import miniinfer_cuda as ops
from kernel_benchmark import measure_ms

torch.manual_seed(42)
torch.set_float32_matmul_precision("highest")

print("GPU:", torch.cuda.get_device_name(0))

for m, n, k in [
    (1, 1536, 1536),
    (32, 1536, 1536),
    (128, 1536, 1536),
    (256, 256, 256),
    (512, 512, 512),
    (1024, 1024, 1024),
    (2048, 2048, 2048),
]:
    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")

    pt, _ = measure_ms(
        lambda a: a @ b,
        a, 20, 50, 5
    )

    cu, _ = measure_ms(
        lambda a: ops.gemm(a, b),
        a, 20, 50, 5
    )

    flops = 2 * m * n * k

    print(f"\nM={m}, N={n}, K={k}")
    print(f"PyTorch: {pt:.6f} ms")
    print(f"CUDA:    {cu:.6f} ms")
    print(f"PyTorch: {flops / (pt * 1e9):.3f} TFLOPS")
    print(f"CUDA:    {flops / (cu * 1e9):.3f} TFLOPS")
    print(f"Speedup: {pt / cu:.3f}x")
