import argparse
import gc
import statistics

import torch
import torch.nn.functional as F

from miniinfer.runtime.model_runner.qwen2 import MiniQwen


# =========================================
# 1. Build Fixed-Length Input
# =========================================

def build_input(engine, target_length):

    text = (
        "CUDA并行计算能够提高矩阵乘法效率。"
        "Transformer使用KV Cache减少重复计算。"
    )

    base = engine.tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(engine.device)

    repeats = (
        target_length + base.shape[1] - 1
    ) // base.shape[1]

    ids = base.repeat(1, repeats)

    return ids[:, :target_length].contiguous()


# =========================================
# 2. Warmup
# =========================================

@torch.inference_mode()
def warmup(engine, ids, decode_ids):

    engine.reset_cache()

    # Prefill
    engine.forward(ids)

    # Warmup Decode
    for i in range(min(2, decode_ids.shape[1])):

        token = decode_ids[:, i:i + 1]

        engine.forward(token)

    torch.cuda.synchronize()

    engine.reset_cache()


# =========================================
# 3. One Benchmark Run
# =========================================

@torch.inference_mode()
def benchmark_once(engine, ids, decode_ids):

    import time

    engine.reset_cache()
    torch.cuda.synchronize()

    baseline_memory = (
        torch.cuda.memory_allocated() / 1024**2
    )

    torch.cuda.reset_peak_memory_stats()

    # Prefill
    torch.cuda.synchronize()
    start = time.perf_counter()

    logits = engine.forward(ids)

    torch.cuda.synchronize()

    prefill_ms = (
        time.perf_counter() - start
    ) * 1000

    # Decode
    start = time.perf_counter()

    last_logits = logits

    for i in range(decode_ids.shape[1]):
        token = decode_ids[:, i:i + 1]
        last_logits = engine.forward(token)

    torch.cuda.synchronize()

    decode_ms = (
        time.perf_counter() - start
    ) * 1000

    decode_steps = decode_ids.shape[1]
    tpot_ms = decode_ms / decode_steps
    throughput = 1000.0 / tpot_ms

    # Memory
    peak_memory = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    extra_peak = peak_memory - baseline_memory
    cache_memory = engine.get_cache_memory_mb()

    final_logits = last_logits.detach().float().cpu()

    return {
        "prefill_ms": prefill_ms,
        "decode_ms": decode_ms,
        "tpot_ms": tpot_ms,
        "throughput": throughput,
        "cache_memory": cache_memory,
        "peak_memory": peak_memory,
        "extra_peak": extra_peak,
        "final_logits": final_logits,
        "position": engine.position,
    }


# =========================================
# 4. Multiple Runs
# =========================================

def benchmark_mode(
    engine,
    mode,
    ids,
    decode_ids,
    repeats,
):

    print("\n" + "=" * 65)

    print("Cache Mode:", mode)

    engine.set_cache_mode(mode)

    warmup(
        engine,
        ids,
        decode_ids,
    )

    results = []

    for run_id in range(repeats):

        print(
            f"\nRun {run_id + 1}/{repeats}"
        )

        result = benchmark_once(
            engine,
            ids,
            decode_ids,
        )

        results.append(result)

        print(
            f"Prefill: "
            f"{result['prefill_ms']:.2f} ms"
        )

        print(
            f"Decode: "
            f"{result['decode_ms']:.2f} ms"
        )

        print(
            f"TPOT: "
            f"{result['tpot_ms']:.3f} ms"
        )

        print(
            f"Decode Throughput: "
            f"{result['throughput']:.2f} tok/s"
        )

        print(
            f"KV Cache Memory: "
            f"{result['cache_memory']:.2f} MiB"
        )

        print(
            f"Peak VRAM: "
            f"{result['peak_memory']:.2f} MiB"
        )

        print(
            f"Extra Peak VRAM: "
            f"{result['extra_peak']:.2f} MiB"
        )

        print(
            f"Cache Position: "
            f"{result['position']}"
        )

        engine.reset_cache()

    # -------------------------------------
    # Median Statistics
    # -------------------------------------

    summary = {

        "prefill_ms": statistics.median(
            r["prefill_ms"] for r in results
        ),

        "decode_ms": statistics.median(
            r["decode_ms"] for r in results
        ),

        "tpot_ms": statistics.median(
            r["tpot_ms"] for r in results
        ),

        "throughput": statistics.median(
            r["throughput"] for r in results
        ),

        "cache_memory": statistics.median(
            r["cache_memory"] for r in results
        ),

        "peak_memory": statistics.median(
            r["peak_memory"] for r in results
        ),

        "extra_peak": statistics.median(
            r["extra_peak"] for r in results
        ),

        "final_logits": results[-1]["final_logits"],

        "position": results[-1]["position"],
    }

    return summary


# =========================================
# 5. Main Benchmark
# =========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["torch", "cuda"],
        default="cuda",
    )

    parser.add_argument(
        "--decode-steps",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[512, 1024, 2048],
    )

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )

    args = parser.parse_args()

    if args.decode_steps <= 0:
        parser.error("--decode-steps must be positive")

    if args.repeats <= 0:
        parser.error("--repeats must be positive")

    if any(length <= 0 for length in args.lengths):
        parser.error("All context lengths must be positive")

    max_seq_len = (
        max(args.lengths) + args.decode_steps
    )

    print("\n========== KV Cache Comparison ==========")

    print("Backend:", args.backend)

    print("Context Lengths:", args.lengths)

    print("Decode Steps:", args.decode_steps)

    print("Repeats:", args.repeats)

    print("Max Sequence Length:", max_seq_len)

    # -------------------------------------
    # Load One Model
    # -------------------------------------

    engine = MiniQwen(
        model_path=args.model,
        backend=args.backend,
        max_seq_len=max_seq_len,
    )

    all_results = {}

    # -------------------------------------
    # Same Inputs for Both Modes
    # -------------------------------------

    inputs = {}

    for length in args.lengths:

        ids = build_input(
            engine,
            length,
        )

        decode_ids = ids[
            :, :args.decode_steps
        ].contiguous()

        inputs[length] = (
            ids,
            decode_ids,
        )

    # -------------------------------------
    # Run Two Cache Modes
    # -------------------------------------

    for mode in [
        "dynamic",
        "preallocated",
    ]:

        all_results[mode] = {}

        for length in args.lengths:

            print("\n" + "#" * 65)

            print("Context Length:", length)

            ids, decode_ids = inputs[length]

            summary = benchmark_mode(
                engine=engine,
                mode=mode,
                ids=ids,
                decode_ids=decode_ids,
                repeats=args.repeats,
            )

            all_results[mode][length] = summary

    # =====================================
    # 6. Final Comparison
    # =====================================

    print("\n\n========== FINAL COMPARISON ==========")

    print(
        f"{'Context':>9}"
        f"{'Mode':>16}"
        f"{'Prefill(ms)':>14}"
        f"{'TPOT(ms)':>12}"
        f"{'Tok/s':>12}"
        f"{'Peak MiB':>12}"
    )

    for length in args.lengths:

        for mode in [
            "dynamic",
            "preallocated",
        ]:

            r = all_results[mode][length]

            print(
                f"{length:>9}"
                f"{mode:>16}"
                f"{r['prefill_ms']:>14.2f}"
                f"{r['tpot_ms']:>12.3f}"
                f"{r['throughput']:>12.2f}"
                f"{r['peak_memory']:>12.2f}"
            )

        # ---------------------------------
        # Speedup
        # ---------------------------------

        dynamic = all_results[
            "dynamic"
        ][length]

        preallocated = all_results[
            "preallocated"
        ][length]

        speedup = (
            dynamic["tpot_ms"]
            / preallocated["tpot_ms"]
        )

        improvement = (
            dynamic["tpot_ms"]
            - preallocated["tpot_ms"]
        ) / dynamic["tpot_ms"] * 100

        cosine = F.cosine_similarity(
            dynamic["final_logits"].flatten(),
            preallocated["final_logits"].flatten(),
            dim=0,
        ).item()

        print("-" * 65)

        print(
            f"Context: {length}"
        )

        print(
            f"Decode Speedup: {speedup:.3f}x"
        )

        print(
            f"TPOT Reduction: {improvement:.2f}%"
        )

        print(
            f"Final Logits Cosine: {cosine:.8f}"
        )

        print(
            f"Cache Position: "
            f"{preallocated['position']}"
        )

    # -------------------------------------
    # Cleanup
    # -------------------------------------

    del engine

    gc.collect()

    torch.cuda.empty_cache()

    print("\n========== BENCHMARK FINISHED ==========")


if __name__ == "__main__":
    main()
