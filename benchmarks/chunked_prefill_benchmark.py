import argparse
import statistics
import time

import torch

from miniinfer.runtime.model_runner.qwen2 import MiniQwen

from miniinfer.runtime.chunked_scheduler import (
    ChunkedScheduler,
)


SHORT_PROMPTS = [
    "请详细介绍CUDA编程。",
    "请详细解释GPU并行计算。",
]


def build_long_prompt(repeats):

    return (
        "你是一名人工智能基础设施领域的专家。"
        "请准确解释GPU计算、模型推理、显存管理"
        "和分布式系统中的技术原理。"
    ) * repeats + "请详细解释PagedAttention。"


def percentile(values, p):

    if not values:
        raise ValueError("Empty latency samples")

    values = sorted(values)

    index = (len(values) - 1) * p / 100

    low = int(index)

    high = min(
        low + 1,
        len(values) - 1,
    )

    weight = index - low

    return (
        values[low] * (1 - weight)
        + values[high] * weight
    )


# =====================================
# Run One Mixed Workload
# =====================================

def run_case(
    engine,
    chunk_size,
    long_prompt,
    short_tokens,
    long_tokens,
):

    concurrency = 3

    # chunk_size == 0 means full prefill.

    if chunk_size == 0:

        actual_chunk = engine.max_seq_len

        budget = (
            engine.max_seq_len + concurrency
        )

    else:

        actual_chunk = chunk_size
        budget = chunk_size

    scheduler = ChunkedScheduler(
        engine=engine,
        max_running_requests=concurrency,
        max_cached_blocks=0,
        chunk_size=actual_chunk,
        token_budget=budget,
    )

    scheduler.eos_ids = set()

    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    # =====================================
    # 1. Start two short requests
    # =====================================

    short_ids = [
        scheduler.submit(
            prompt,
            max_new_tokens=short_tokens,
        )
        for prompt in SHORT_PROMPTS
    ]

    while any(
        len(
            scheduler.requests[rid].generated_ids
        ) < 3
        for rid in short_ids
    ):

        scheduler.step()

    assert all(
        rid in scheduler.running
        for rid in short_ids
    )

    # =====================================
    # 2. Inject a long request
    # =====================================

    long_id = scheduler.submit(
        long_prompt,
        max_new_tokens=long_tokens,
    )

    long_request = scheduler.requests[
        long_id
    ]

    arrival = long_request.arrival_time

    # Check that all three requests can coexist.
    # Avoid measuring KV capacity queueing.

    required_blocks = sum(
        (
            scheduler.requests[rid].required_tokens
            + engine.block_size - 1
        ) // engine.block_size
        for rid in short_ids + [long_id]
    )

    if required_blocks > engine.pool.num_blocks:

        scheduler.run()

        scheduler.clear_prefix_cache()

        raise ValueError(
            "Workload exceeds shared KV pool capacity"
        )

    # =====================================
    # 3. Finish all requests
    # =====================================

    scheduler.run()

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    # =====================================
    # 4. Collect short request ITLs
    # =====================================

    short_itls = []

    for rid in short_ids:

        times = scheduler.token_times[rid]

        for a, b in zip(
            times,
            times[1:],
        ):

            # Only analyze intervals ending
            # after the long request arrives.

            if b >= arrival:

                short_itls.append(
                    (b - a) * 1000
                )

    if not short_itls:
        raise RuntimeError("No ITL samples")

    long = scheduler.finished[long_id]

    chunks = scheduler.prefill_history[
        long_id
    ]

    total_generated = sum(
        len(r.generated_ids)
        for r in scheduler.finished.values()
    )

    assert total_generated == (
        2 * short_tokens + long_tokens
    )

    assert len(
        scheduler.finished
    ) == 3

    assert sum(chunks) == long.prompt_length

    assert all(
        row["total"] <= budget
        for row in scheduler.round_history
    )

    result = {

        "throughput":
            total_generated / elapsed,

        "mean_itl":
            statistics.mean(short_itls),

        "p95_itl":
            percentile(short_itls, 95),

        "p99_itl":
            percentile(short_itls, 99),

        "max_itl":
            max(short_itls),

        "long_ttft":
            long.ttft_ms,

        "long_chunks":
            len(chunks),

        "long_prompt":
            long.prompt_length,

        "peak_mib":
            torch.cuda.max_memory_allocated()
            / 1024**2,
    }

    scheduler.clear_prefix_cache()

    assert (
        engine.pool.manager.num_free_blocks
        == engine.pool.num_blocks
    )

    return result


# =====================================
# Benchmark Main
# =====================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--chunk-sizes",
        type=int,
        nargs="+",
        default=[128, 256, 512],
    )

    parser.add_argument(
        "--long-repeats",
        type=int,
        default=80,
    )

    parser.add_argument(
        "--short-tokens",
        type=int,
        default=48,
    )

    parser.add_argument(
        "--long-tokens",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if (
        args.short_tokens < 4
        or args.long_tokens < 1
        or args.long_repeats < 1
        or args.repeats < 1
        or min(args.chunk_sizes) < 3
        or max(args.chunk_sizes) > 4096
    ):

        parser.error("Invalid benchmark arguments")

    engine = MiniQwen(
        backend="cuda",
        cache_mode="paged_cuda",
        max_seq_len=4096,
        block_size=16,
    )

    prompt = build_long_prompt(
        args.long_repeats
    )

    long_length = engine.encode(
        prompt
    ).shape[1]

    if (
        long_length + args.long_tokens - 1
        > engine.max_seq_len
    ):

        parser.error(
            "Long request exceeds context capacity"
        )

    modes = [
        0,
        *dict.fromkeys(args.chunk_sizes),
    ]

    print("\n========== Workload ==========")

    print("Long prompt tokens:", long_length)

    print("Short requests:", 2)

    print(
        "Short output tokens:",
        args.short_tokens,
    )

    print(
        "Long output tokens:",
        args.long_tokens,
    )

    print("Prefix caching: OFF")

    # =====================================
    # Warmup
    # =====================================

    for mode in modes:

        run_case(
            engine=engine,
            chunk_size=mode,
            long_prompt=prompt,
            short_tokens=args.short_tokens,
            long_tokens=args.long_tokens,
        )

    # =====================================
    # Measured Runs
    # =====================================

    records = {
        mode: []
        for mode in modes
    }

    for repeat in range(args.repeats):

        # Rotate execution order.

        offset = repeat % len(modes)

        order = (
            modes[offset:] + modes[:offset]
        )

        for mode in order:

            result = run_case(
                engine=engine,
                chunk_size=mode,
                long_prompt=prompt,
                short_tokens=args.short_tokens,
                long_tokens=args.long_tokens,
            )

            records[mode].append(result)

            name = (
                "Full"
                if mode == 0
                else str(mode)
            )

            print(
                f"Mode={name} | "
                f"Run={repeat + 1} | "
                f"Tok/s={result['throughput']:.2f} | "
                f"P95={result['p95_itl']:.2f} ms | "
                f"P99={result['p99_itl']:.2f} ms | "
                f"Max={result['max_itl']:.2f} ms | "
                f"Long TTFT={result['long_ttft']:.2f} ms"
            )

    # =====================================
    # Median Summary
    # =====================================

    summary = {}

    for mode, runs in records.items():

        summary[mode] = {
            key: statistics.median(
                r[key] for r in runs
            )
            for key in runs[0]
        }

    print("\n========== FINAL COMPARISON ==========")

    print(
        f"{'Mode':>8}"
        f"{'Tok/s':>11}"
        f"{'MeanITL':>11}"
        f"{'P95ITL':>11}"
        f"{'P99ITL':>11}"
        f"{'MaxITL':>11}"
        f"{'LongTTFT':>12}"
        f"{'Chunks':>8}"
        f"{'PeakMiB':>11}"
    )

    for mode in modes:

        r = summary[mode]

        name = (
            "Full"
            if mode == 0
            else str(mode)
        )

        print(
            f"{name:>8}"
            f"{r['throughput']:>11.2f}"
            f"{r['mean_itl']:>11.2f}"
            f"{r['p95_itl']:>11.2f}"
            f"{r['p99_itl']:>11.2f}"
            f"{r['max_itl']:>11.2f}"
            f"{r['long_ttft']:>12.2f}"
            f"{r['long_chunks']:>8.0f}"
            f"{r['peak_mib']:>11.2f}"
        )

    baseline = summary[0]

    print("\n========== LATENCY REDUCTION ==========")

    for mode in modes[1:]:

        r = summary[mode]

        p99_reduction = (
            1 - r["p99_itl"]
            / baseline["p99_itl"]
        ) * 100

        max_reduction = (
            1 - r["max_itl"]
            / baseline["max_itl"]
        ) * 100

        throughput_ratio = (
            r["throughput"]
            / baseline["throughput"]
        )

        print(
            f"Chunk={mode} | "
            f"P99 reduction={p99_reduction:.2f}% | "
            f"Max ITL reduction={max_reduction:.2f}% | "
            f"Throughput ratio={throughput_ratio:.3f}x"
        )

    print(
        "\nAll Chunked Prefill benchmarks: PASS"
    )


if __name__ == "__main__":
    main()
