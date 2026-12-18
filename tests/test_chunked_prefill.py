import torch
import torch.nn.functional as F

from miniinfer.runtime.model_runner.qwen2 import MiniQwen

from miniinfer.runtime.chunked_scheduler import (
    ChunkedScheduler,
)


COMMON = (
    "你是一名人工智能基础设施领域的专家。"
    "请准确解释GPU计算、模型推理、显存管理"
    "和分布式系统中的技术原理。"
) * 16


def check_cleanup(scheduler):

    assert not scheduler.waiting
    assert not scheduler.running
    assert not scheduler.pool.valid_lengths

    scheduler.clear_prefix_cache()

    assert (
        scheduler.pool.manager.num_free_blocks
        == scheduler.pool.num_blocks
    )


# =====================================
# 1. Full vs Chunked Prefill
# =====================================

@torch.inference_mode()
def test_logits(engine):

    ids = engine.encode(
        COMMON + "请介绍CUDA。"
    )

    length = ids.shape[1]

    engine.reset_cache()

    reference = engine.forward(
        ids
    ).float().cpu()

    print("\n========== Logits Test ==========")

    for chunk_size in [32, 64, 128, 256]:

        engine.reset_cache()

        chunks = 0

        for start in range(
            0, length, chunk_size
        ):

            chunk = ids[
                :, start:start + chunk_size
            ].contiguous()

            logits = engine.forward(chunk)

            chunks += 1

        actual = logits.float().cpu()

        cosine = F.cosine_similarity(
            reference.flatten(),
            actual.flatten(),
            dim=0,
        ).item()

        same_top1 = (
            reference.argmax().item()
            == actual.argmax().item()
        )

        print(
            f"Chunk={chunk_size} | "
            f"Chunks={chunks} | "
            f"Cosine={cosine:.8f} | "
            f"Same top1={same_top1}"
        )

        assert cosine > 0.999

        assert engine.position == length

    engine.reset_cache()

    assert engine.pool.manager.num_used_blocks == 0

    print("Chunked prefill logits: PASS")


# =====================================
# 2. Decode-Prefill Interleaving
# =====================================

@torch.inference_mode()
def test_interleaving(engine):

    scheduler = ChunkedScheduler(
        engine=engine,
        max_running_requests=2,
        max_cached_blocks=0,
        chunk_size=64,
        token_budget=64,
    )

    scheduler.eos_ids = set()

    short_id = scheduler.submit(
        "请详细介绍CUDA。",
        max_new_tokens=24,
    )

    # Finish the short request's prefill.

    while not scheduler.requests[
        short_id
    ].generated_ids:

        scheduler.step()

    short = scheduler.requests[short_id]

    assert len(short.generated_ids) == 1

    long_id = scheduler.submit(
        COMMON + "请解释PagedAttention。",
        max_new_tokens=4,
    )

    long = scheduler.requests[long_id]

    assert long.prompt_length > 64

    # One scheduling iteration:
    # short decode + long prefill chunk.

    scheduler.step()

    assert len(short.generated_ids) == 2

    assert long.position > 0

    assert long.position < long.prompt_length

    assert not long.generated_ids

    assert all(
        length == long.position
        for length in
        engine.pool.valid_lengths[long_id]
    )

    row = scheduler.round_history[-1]

    assert row["decode"] == 1
    assert row["prefill"] == 63
    assert row["total"] == 64

    print("\nDecode during partial prefill: PASS")

    # Another round must continue both requests.

    previous_position = long.position

    scheduler.step()

    assert len(short.generated_ids) == 3

    assert long.position > previous_position

    print("Incremental prefill progress: PASS")

    scheduler.run()

    assert len(short.generated_ids) == 24

    assert len(long.generated_ids) == 4

    assert sum(
        scheduler.prefill_history[long_id]
    ) == long.prompt_length

    assert len(
        scheduler.prefill_history[long_id]
    ) > 1

    assert all(
        row["total"] <= scheduler.token_budget
        for row in scheduler.round_history
    )

    assert len(
        scheduler.get_itls(short_id)
    ) == 23

    assert len(
        scheduler.get_itls(long_id)
    ) == 3

    print("Token budget enforcement: PASS")
    print("ITL timestamp recording: PASS")

    scheduler.print_chunk_stats()

    check_cleanup(scheduler)

    print("Interleaving cache cleanup: PASS")


# =====================================
# 3. Prefix Caching Integration
# =====================================

@torch.inference_mode()
def test_prefix(engine):

    scheduler = ChunkedScheduler(
        engine=engine,
        max_running_requests=2,
        max_cached_blocks=64,
        chunk_size=16,
        token_budget=16,
    )

    scheduler.eos_ids = set()

    cold_id = scheduler.submit(
        COMMON + "请介绍CUDA。",
        max_new_tokens=1,
    )

    scheduler.run()

    cold = scheduler.finished[cold_id]

    assert cold.cached_prefix_tokens == 0

    warm_id = scheduler.submit(
        COMMON + "请介绍KV Cache。",
        max_new_tokens=4,
    )

    scheduler.run()

    warm = scheduler.finished[warm_id]

    cached = warm.cached_prefix_tokens

    computed = sum(
        scheduler.prefill_history[warm_id]
    )

    print("\n========== Prefix + Chunked ==========")

    print("Prompt tokens:", warm.prompt_length)

    print("Cached tokens:", cached)

    print("Computed tokens:", computed)

    assert cached > 0

    assert cached % engine.block_size == 0

    assert computed == (
        warm.prompt_length - cached
    )

    assert len(warm.generated_ids) == 4

    assert scheduler.prefix_hits == 1
    assert scheduler.prefix_misses == 1

    assert all(
        size <= 16
        for size in scheduler.prefill_history[warm_id]
    )

    check_cleanup(scheduler)

    print("Prefix-aware chunked prefill: PASS")


def main():

    engine = MiniQwen(
        backend="cuda",
        cache_mode="paged_cuda",
        max_seq_len=4096,
        block_size=16,
    )

    test_logits(engine)

    test_interleaving(engine)

    test_prefix(engine)

    print(
        "\nAll Chunked Prefill tests: PASS"
    )


if __name__ == "__main__":
    main()
