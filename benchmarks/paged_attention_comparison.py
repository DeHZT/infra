import argparse
import statistics

import torch
import torch.nn.functional as F

from miniinfer.runtime.model_runner.qwen2 import MiniQwen

from kv_cache_comparison import (
    build_input,
    warmup,
    benchmark_once,
)


MODES = [
    "dynamic",
    "preallocated",
    "paged",
    "paged_cuda",
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["torch", "cuda"],
        default="cuda",
    )

    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[512, 1024, 2048],
    )

    parser.add_argument(
        "--decode-steps",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    if (
        min(args.lengths) <= 0
        or args.decode_steps <= 0
        or args.repeats <= 0
        or args.block_size <= 0
    ):
        parser.error("Invalid benchmark configuration")

    capacity = (
        max(args.lengths)
        + args.decode_steps
    )

    engine = MiniQwen(
        backend=args.backend,
        max_seq_len=capacity,
        block_size=args.block_size,
    )

    all_results = {}

    for length in args.lengths:

        ids = build_input(
            engine,
            length,
        )

        decode_ids = build_input(
            engine,
            args.decode_steps,
        )

        records = {
            mode: []
            for mode in MODES
        }

        print("\n" + "=" * 65)
        print("Context Length:", length)

        for repeat in range(args.repeats):

            # Rotate benchmark order.
            offset = repeat % len(MODES)

            order = (
                MODES[offset:]
                + MODES[:offset]
            )

            for mode in order:

                engine.set_cache_mode(mode)

                warmup(
                    engine,
                    ids,
                    decode_ids,
                )

                result = benchmark_once(
                    engine,
                    ids,
                    decode_ids,
                )

                assert result["position"] == (
                    length + args.decode_steps
                )

                records[mode].append(result)

                print(
                    f"Run {repeat + 1} | "
                    f"{mode:>12} | "
                    f"Prefill: {result['prefill_ms']:.2f} ms | "
                    f"TPOT: {result['tpot_ms']:.3f} ms"
                )

                engine.reset_cache()

        all_results[length] = records

    # =====================================
    # Final comparison
    # =====================================

    print("\n========== FINAL COMPARISON ==========")

    print(
        f"{'Context':>8}"
        f"{'Mode':>16}"
        f"{'Prefill(ms)':>14}"
        f"{'TPOT(ms)':>12}"
        f"{'Tok/s':>10}"
        f"{'Cache MiB':>12}"
        f"{'Peak MiB':>12}"
    )

    for length in args.lengths:

        records = all_results[length]

        summary = {}

        for mode in MODES:

            runs = records[mode]

            r = {
                key: statistics.median(
                    item[key]
                    for item in runs
                )
                for key in [
                    "prefill_ms",
                    "tpot_ms",
                    "cache_memory",
                    "peak_memory",
                ]
            }

            summary[mode] = r

            throughput = (
                1000 / r["tpot_ms"]
            )

            print(
                f"{length:>8}"
                f"{mode:>16}"
                f"{r['prefill_ms']:>14.2f}"
                f"{r['tpot_ms']:>12.3f}"
                f"{throughput:>10.2f}"
                f"{r['cache_memory']:>12.2f}"
                f"{r['peak_memory']:>12.2f}"
            )

        reference = records[
            "dynamic"
        ][-1]["final_logits"]

        for mode in [
            "preallocated",
            "paged",
            "paged_cuda",
        ]:

            actual = records[
                mode
            ][-1]["final_logits"]

            cosine = F.cosine_similarity(
                reference.flatten(),
                actual.flatten(),
                dim=0,
            ).item()

            speedup = (
                summary["dynamic"]["tpot_ms"]
                / summary[mode]["tpot_ms"]
            )

            print(
                f"  {mode}: "
                f"Speedup={speedup:.3f}x, "
                f"Cosine={cosine:.8f}"
            )

            assert cosine > 0.999

        paged_tpot = summary["paged"]["tpot_ms"]

        cuda_tpot = summary["paged_cuda"]["tpot_ms"]

        speedup = paged_tpot / cuda_tpot

        reduction = (
            1 - cuda_tpot / paged_tpot
        ) * 100

        print(
            f"  Paged CUDA Speedup: {speedup:.3f}x"
        )

        print(
            f"  Paged TPOT Reduction: {reduction:.2f}%"
        )

        print("-" * 84)

    print("\nAll benchmark cases: PASS")


if __name__ == "__main__":
    main()
