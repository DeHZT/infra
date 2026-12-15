import torch
import miniinfer_cuda as ops

from kernel_benchmark import measure_ms

torch.manual_seed(42)


def bench(name, fn, x):
    ms, _ = measure_ms(fn, x, 20, 100, 5)
    print(f"{name:<25} {ms * 1000:>10.3f} us")
    return ms


print("GPU:", torch.cuda.get_device_name(0))

print("\n========== Reduce ==========")

for n in [1024, 65536, 1048576, 16777216]:
    x = torch.randn(n, device="cuda")

    print(f"\nN = {n:,}")

    bench("PyTorch", torch.sum, x)
    v1 = bench("Reduce V1", ops.reduce_sum, x)
    v2 = bench("Reduce V2", ops.reduce_sum_v2, x)

    print(f"V2/V1 speedup: {v1 / v2:.3f}x")


print("\n========== Softmax / RMSNorm ==========")

for rows in [1, 32, 512, 2048]:
    hidden = 1536

    x = torch.randn(rows, hidden, device="cuda")
    w = torch.ones(hidden, device="cuda")

    print(f"\nShape = [{rows}, {hidden}]")

    t1 = bench(
        "PyTorch Softmax",
        lambda x: torch.softmax(x, dim=-1), x
    )
    t2 = bench("CUDA Softmax", ops.softmax, x)

    print(f"Softmax speedup: {t1 / t2:.3f}x")

    t1 = bench(
        "PyTorch RMSNorm (eager)",
        lambda x: x * torch.rsqrt(
            x.square().mean(-1, keepdim=True) + 1e-6
        ) * w,
        x
    )
    t2 = bench(
        "CUDA RMSNorm",
        lambda x: ops.rmsnorm(x, w, 1e-6),
        x
    )

    print(f"RMSNorm speedup: {t1 / t2:.3f}x")
