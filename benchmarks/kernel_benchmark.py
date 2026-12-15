import argparse
import statistics
import torch

from miniinfer.kernels.cuda import cuda_reduce_sum


def measure_ms(fn, x, warmup, iterations, repeats):
    for _ in range(warmup):
        fn(x)
    torch.cuda.synchronize()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for _ in range(iterations):
            fn(x)
        end.record()
        end.synchronize()

        samples.append(start.elapsed_time(end) / iterations)

    return statistics.median(samples), min(samples)


def main():
    parser = argparse.ArgumentParser(description="Benchmark Mini-InferenceLab CUDA Reduce")
    parser.add_argument(
        "--sizes",
        default="1024,65536,1048576,16777216",
        help="Comma-separated number of FP32 elements",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available. Check the PyTorch/CUDA environment.")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"PyTorch: {torch.__version__} | CUDA runtime: {torch.version.cuda}")
    print()
    print(f"{'N':>12} {'torch.sum ms':>15} {'custom ms':>15} {'speedup':>10}")
    print("-" * 58)

    for n in [int(v.strip()) for v in args.sizes.split(",") if v.strip()]:
        x = torch.randn(n, device="cuda", dtype=torch.float32)

        custom = cuda_reduce_sum(x)
        reference = torch.sum(x).reshape(1)
        torch.testing.assert_close(custom, reference, rtol=2e-4, atol=2e-3)

        torch_ms, _ = measure_ms(torch.sum, x, args.warmup, args.iterations, args.repeats)
        custom_ms, _ = measure_ms(
            cuda_reduce_sum, x, args.warmup, args.iterations, args.repeats
        )

        speedup = torch_ms / custom_ms
        print(f"{n:>12,d} {torch_ms:>15.6f} {custom_ms:>15.6f} {speedup:>9.3f}x")


if __name__ == "__main__":
    main()
