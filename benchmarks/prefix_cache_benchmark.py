import argparse
import statistics
import time

import torch

from miniinfer.runtime.model_runner.qwen2 import MiniQwen

from miniinfer.runtime.continuous_scheduler import (
    ContinuousScheduler,
)

from miniinfer.runtime.prefix_scheduler import (
    PrefixScheduler,
)


def build_prompts(repeats):

    prefix = (
        "你是一名人工智能基础设施领域的专家。"
        "请准确解释GPU计算、模型推理、显存管理"
        "和分布式系统中的技术原理。"
    ) * repeats

    return [
        prefix + "请解释CUDA。",
        prefix + "请解释KV Cache。",
        prefix + "请解释PagedAttention。",
    ]


def run_case(
    engine,
    prompts,
    enabled,
    max_tokens,
):

    if enabled:

        scheduler = PrefixScheduler(
            engine,
            max_running_requests=1,
            max_cached_blocks=128,
        )

    else:

        scheduler = ContinuousScheduler(
            engine,
            max_running_requests=1,
        )

    scheduler.eos_ids = set()

    records = []

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    # Submit requests sequentially to measure
    # cold-cache and warm-cache TTFT separately.

    for prompt in prompts:

        request_id = scheduler.submit(
            prompt,
            max_new_tokens=max_tokens,
        )

        scheduler.run()

        request = scheduler.finished[
            request_id
        ]

        cached = getattr(
            request,
            "cached_prefix_tokens",
            0,
        )

        records.append({
            "ttft": request.ttft_ms,
            "tokens": request.prompt_length,
            "cached": cached,
            "generated": len(
                request.generated_ids
            ),
        })

        print(
            f"Prefix={'ON' if enabled else 'OFF'} | "
            f"Prompt={request.prompt_length} | "
            f"Cached={cached} | "
            f"TTFT={request.ttft_ms:.2f} ms"
        )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    result = {

        "cold_ttft": records[0]["ttft"],

        "warm_ttft": statistics.mean(
            r["ttft"] for r in records[1:]
        ),

        "throughput": sum(
            r["generated"] for r in records
        ) / elapsed,

        "reuse_rate": sum(
            r["cached"] for r in records
        ) / sum(
            r["tokens"] for r in records
        ),

        "peak": (
            torch.cuda.max_memory_allocated()
            / 1024**2
        ),
    }

    if enabled:

        assert scheduler.prefix_hits == 2

        scheduler.clear_prefix_cache()

    assert (
        engine.pool.manager.num_free_blocks
        == engine.pool.num_blocks
    )

    return result


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--prefix-repeats",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if min(
        args.prefix_repeats,
        args.max_tokens,
        args.repeats,
    ) <= 0:
        parser.error("Invalid configuration")

    engine = MiniQwen(
        backend="cuda",
        cache_mode="paged_cuda",
        max_seq_len=4096,
        block_size=16,
    )

    prompts = build_prompts(
        args.prefix_repeats
    )

    # Warm the CUDA extensions and model.

    warmup = ContinuousScheduler(
        engine,
        max_running_requests=2,
    )

    warmup.eos_ids = set()

    warmup.submit("你好", 4)
    warmup.submit("介绍CUDA", 4)

    warmup.run()

    records = {
        False: [],
        True: [],
    }

    for i in range(args.repeats):

        order = (
            [False, True]
            if i % 2 == 0
            else [True, False]
        )

        for enabled in order:

            result = run_case(
                engine,
                prompts,
                enabled,
                args.max_tokens,
            )

            records[enabled].append(result)

    summary = {}

    for enabled, runs in records.items():

        summary[enabled] = {
            key: statistics.median(
                r[key] for r in runs
            )
            for key in runs[0]
        }

    print("\n========== FINAL COMPARISON ==========")

    print(
        f"{'Prefix':>8}"
        f"{'ColdTTFT':>14}"
        f"{'WarmTTFT':>14}"
        f"{'Tok/s':>12}"
        f"{'Reuse(%)':>12}"
        f"{'PeakMiB':>12}"
    )

    for enabled in [False, True]:

        r = summary[enabled]

        mode = "ON" if enabled else "OFF"

        print(
            f"{mode:>8}"
            f"{r['cold_ttft']:>14.2f}"
            f"{r['warm_ttft']:>14.2f}"
            f"{r['throughput']:>12.2f}"
            f"{r['reuse_rate'] * 100:>12.2f}"
            f"{r['peak']:>12.2f}"
        )

    off = summary[False]["warm_ttft"]

    on = summary[True]["warm_ttft"]

    print(
        f"\nWarm TTFT Speedup: "
        f"{off / on:.3f}x"
    )

    print(
        f"Warm TTFT Reduction: "
        f"{(1 - on / off) * 100:.2f}%"
    )

    print("\nAll Prefix Cache benchmarks: PASS")


if __name__ == "__main__":
    main()
