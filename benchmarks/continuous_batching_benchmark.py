import argparse
import statistics
import time

import torch

from miniinfer.runtime.model_runner.qwen2 import MiniQwen

from miniinfer.runtime.request_scheduler import (
    RequestScheduler,
)

from miniinfer.runtime.continuous_scheduler import (
    ContinuousScheduler,
)


PROMPTS = [
    "请解释什么是CUDA。",
    "请介绍KV Cache的工作原理。",
    "请解释Transformer的Attention机制。",
    "什么是GPU并行计算？",
    "请介绍INT8模型量化。",
    "解释PagedAttention的作用。",
    "什么是Continuous Batching？",
    "介绍大语言模型推理的Prefill与Decode阶段。",
]


def run_case(
    engine,
    mode,
    concurrency,
    max_tokens,
):

    scheduler_cls = (
        ContinuousScheduler
        if mode == "batched"
        else RequestScheduler
    )

    scheduler = scheduler_cls(
        engine,
        max_running_requests=concurrency,
    )

    # Use fixed output lengths for fair comparison.

    scheduler.eos_ids = set()

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    for prompt in PROMPTS:

        scheduler.submit(
            prompt,
            max_new_tokens=max_tokens,
        )

    results = scheduler.run()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    total_tokens = sum(
        len(r.generated_ids)
        for r in results.values()
    )

    assert total_tokens == (
        len(PROMPTS) * max_tokens
    )

    assert (
        scheduler.pool.manager.num_free_blocks
        == scheduler.pool.num_blocks
    )

    ttft = statistics.mean(
        r.ttft_ms
        for r in results.values()
    )

    tpot = statistics.mean(
        r.tpot_ms
        for r in results.values()
    )

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    if mode == "batched":

        mean_batch = (
            scheduler.decode_tokens
            / max(scheduler.decode_batches, 1)
        )

    else:

        mean_batch = 1.0

    return {
        "throughput": total_tokens / elapsed,
        "elapsed": elapsed,
        "ttft": ttft,
        "tpot": tpot,
        "peak": peak_memory,
        "batch": mean_batch,
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--concurrency",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if (
        min(args.concurrency) <= 0
        or max(args.concurrency) > len(PROMPTS)
        or args.max_tokens <= 1
        or args.repeats <= 0
    ):
        parser.error("Invalid configuration")

    engine = MiniQwen(
        backend="cuda",
        cache_mode="paged_cuda",
        max_seq_len=4096,
        block_size=16,
    )

    # =====================================
    # Warmup Both Execution Paths
    # =====================================

    for scheduler_cls in [
        RequestScheduler,
        ContinuousScheduler,
    ]:

        warmup = scheduler_cls(
            engine,
            max_running_requests=2,
        )

        warmup.eos_ids = set()

        for prompt in PROMPTS[:2]:

            warmup.submit(
                prompt,
                max_new_tokens=4,
            )

        warmup.run()

    torch.cuda.synchronize()

    # =====================================
    # Benchmark
    # =====================================

    results = {}

    for concurrency in args.concurrency:

        records = {
            "interleaved": [],
            "batched": [],
        }

        for repeat in range(args.repeats):

            modes = [
                "interleaved",
                "batched",
            ]

            if repeat % 2:
                modes.reverse()

            for mode in modes:

                result = run_case(
                    engine=engine,
                    mode=mode,
                    concurrency=concurrency,
                    max_tokens=args.max_tokens,
                )

                records[mode].append(result)

                print(
                    f"Concurrency={concurrency} | "
                    f"Mode={mode} | "
                    f"Run={repeat + 1} | "
                    f"Throughput="
                    f"{result['throughput']:.2f} tok/s | "
                    f"Batch={result['batch']:.2f}"
                )

        results[concurrency] = {}

        for mode, runs in records.items():

            results[concurrency][mode] = {
                key: statistics.median(
                    item[key] for item in runs
                )
                for key in runs[0]
            }

    # =====================================
    # Final Report
    # =====================================

    print("\n========== FINAL COMPARISON ==========")

    print(
        f"{'Conc':>6}"
        f"{'Mode':>15}"
        f"{'Tok/s':>12}"
        f"{'TTFT(ms)':>13}"
        f"{'TPOT(ms)':>13}"
        f"{'Batch':>9}"
        f"{'Peak MiB':>12}"
    )

    for concurrency in args.concurrency:

        records = results[concurrency]

        for mode in [
            "interleaved",
            "batched",
        ]:

            r = records[mode]

            print(
                f"{concurrency:>6}"
                f"{mode:>15}"
                f"{r['throughput']:>12.2f}"
                f"{r['ttft']:>13.2f}"
                f"{r['tpot']:>13.2f}"
                f"{r['batch']:>9.2f}"
                f"{r['peak']:>12.2f}"
            )

        speedup = (
            records["batched"]["throughput"]
            / records["interleaved"]["throughput"]
        )

        print(
            f"  Batched Speedup: {speedup:.3f}x"
        )

        print("-" * 80)

    print("\nAll benchmark cases: PASS")


if __name__ == "__main__":
    main()
