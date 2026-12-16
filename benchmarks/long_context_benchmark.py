import argparse
import time
import gc

import torch

from miniinfer.runtime.model_runner.qwen2 import MiniQwen


def build_input(engine, target_length):
    """
    构造指定 Token 数量的输入。
    使用重复的自然语言文本进行压力测试。
    """

    text = (
        "CUDA并行计算能够提高矩阵乘法和注意力计算效率。"
        "Transformer模型使用KV Cache减少重复计算。"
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


@torch.inference_mode()
def benchmark(engine, length):

    engine.reset_cache()

    ids = build_input(engine, length)

    torch.cuda.synchronize()

    baseline_memory = (
        torch.cuda.memory_allocated() / 1024**2
    )

    torch.cuda.reset_peak_memory_stats()

    try:

        # =========================
        # Prefill
        # =========================

        start = time.perf_counter()

        logits = engine.forward(ids)

        torch.cuda.synchronize()

        prefill_time = (
            time.perf_counter() - start
        ) * 1000

        # =========================
        # Decode one token
        # =========================

        next_id = logits[:, -1].argmax(
            dim=-1,
            keepdim=True,
        )

        start = time.perf_counter()

        engine.forward(next_id)

        torch.cuda.synchronize()

        decode_time = (
            time.perf_counter() - start
        ) * 1000

        # =========================
        # Memory
        # =========================

        peak_memory = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        print(f"\nContext Length: {length}")
        print(f"Prefill: {prefill_time:.2f} ms")
        print(
            f"Prefill Throughput: "
            f"{length / (prefill_time / 1000):.2f} tok/s"
        )
        print(f"Decode Latency: {decode_time:.2f} ms")
        print(
            f"Baseline VRAM: {baseline_memory:.2f} MiB"
        )
        print(
            f"Peak VRAM: {peak_memory:.2f} MiB"
        )
        print(
            f"Cache Position: {engine.position}"
        )

        return True

    except torch.cuda.OutOfMemoryError:

        print(
            f"\n[OOM] Context length {length} "
            f"exceeded available GPU memory."
        )

        return False

    finally:

        engine.reset_cache()

        gc.collect()
        torch.cuda.empty_cache()


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["torch", "cuda"],
        default="cuda",
    )

    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=4097,
    )

    parser.add_argument(
        "--lengths",
        type=int,
        nargs="+",
        default=[512, 1024, 2048, 3072],
    )

    args = parser.parse_args()

    print("========== Long Context Benchmark ==========")

    print("Backend:", args.backend)

    print("Max Sequence Length:", args.max_seq_len)

    engine = MiniQwen(
        backend=args.backend,
        max_seq_len=args.max_seq_len,
    )

    for length in args.lengths:

        if length + 1 > args.max_seq_len:
            print(
                f"Skipping {length}: "
                "insufficient KV Cache capacity"
            )
            continue

        print("\n" + "=" * 45)

        success = benchmark(engine, length)

        if not success:
            print("Stopping benchmark after OOM.")
            break

    print("\n========== Benchmark Finished ==========")


if __name__ == "__main__":
    main()
