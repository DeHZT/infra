import torch
import torch.nn.functional as F

from miniinfer.runtime.model_runner.qwen2 import MiniQwen

from miniinfer.runtime.prefix_cache_manager import (
    PrefixCacheManager,
)

from miniinfer.runtime.prefix_scheduler import (
    PrefixScheduler,
)


COMMON = (
    "你是一名人工智能基础设施领域的专家。"
    "请使用准确、专业且容易理解的中文回答问题。"
    "重点解释技术原理和实际应用。"
) * 12

PROMPT_A = COMMON + "请介绍CUDA。"
PROMPT_B = COMMON + "请介绍KV Cache。"
PROMPT_C = COMMON + "请介绍PagedAttention。"


@torch.inference_mode()
def test_model(engine):

    ids_a = engine.encode(PROMPT_A)
    ids_b = engine.encode(PROMPT_B)

    tokens_a = ids_a[0].tolist()
    tokens_b = ids_b[0].tolist()

    # Full prefill reference.

    engine.reset_cache()

    reference = engine.forward(
        ids_b
    ).float().cpu()

    engine.reset_cache()

    cache = PrefixCacheManager(
        engine.pool,
        max_cached_blocks=64,
    )

    # Compute the first prompt.

    assert cache.acquire(
        "cold", tokens_a, len(tokens_a)
    ) == 0

    engine.request_id = "cold"
    engine.position = 0
    engine._decode_plan = None

    engine.forward(ids_a)

    cache.publish("cold", tokens_a)

    engine.pool.free_request("cold")

    # Reuse the prefix for a different prompt.

    matched = cache.acquire(
        "hit", tokens_b, len(tokens_b)
    )

    assert matched > 0

    assert matched < len(tokens_b)

    engine.request_id = "hit"
    engine.position = matched
    engine._decode_plan = None

    actual = engine.forward(
        ids_b[:, matched:].contiguous()
    ).float().cpu()

    cosine = F.cosine_similarity(
        reference.flatten(),
        actual.flatten(),
        dim=0,
    ).item()

    print("\n========== Prefix Model Test ==========")

    print("Prompt tokens:", len(tokens_b))

    print("Cached tokens:", matched)

    print(
        "Computed tokens:",
        len(tokens_b) - matched,
    )

    print(
        f"Logits cosine: {cosine:.8f}"
    )

    assert cosine > 0.999

    assert engine.position == len(tokens_b)

    engine.pool.free_request("hit")

    cache.clear()

    engine.request_id = "default_request"

    engine.reset_cache()

    assert engine.pool.manager.num_used_blocks == 0

    print("Prefix model logits: PASS")


@torch.inference_mode()
def test_scheduler(engine):

    scheduler = PrefixScheduler(
        engine,
        max_running_requests=2,
        max_cached_blocks=64,
    )

    scheduler.eos_ids = set()

    # Warm the cache with the first request.

    scheduler.submit(
        PROMPT_A,
        max_new_tokens=1,
    )

    scheduler.run()

    # Submit two requests sharing the warm prefix.

    b = scheduler.submit(
        PROMPT_B,
        max_new_tokens=4,
    )

    c = scheduler.submit(
        PROMPT_C,
        max_new_tokens=4,
    )

    scheduler.admit_requests()

    req_b = scheduler.running[b]
    req_c = scheduler.running[c]

    assert req_b.cached_prefix_tokens > 0
    assert req_c.cached_prefix_tokens > 0

    table_b = engine.pool.get_block_table(b)
    table_c = engine.pool.get_block_table(c)

    shared_count = min(
        req_b.cached_prefix_tokens,
        req_c.cached_prefix_tokens,
    ) // engine.pool.block_size

    assert table_b[:shared_count] == (
        table_c[:shared_count]
    )

    assert len(
        set(table_b) & set(table_c)
    ) == shared_count

    print("\nConcurrent prefix sharing: PASS")

    print("Shared physical blocks:", shared_count)

    scheduler.run()

    assert scheduler.prefix_hits == 2

    assert scheduler.prefix_misses == 1

    assert scheduler.max_batch_size == 2

    assert len(
        scheduler.finished[b].generated_ids
    ) == 4

    assert len(
        scheduler.finished[c].generated_ids
    ) == 4

    assert not scheduler.running

    assert not engine.pool.valid_lengths

    scheduler.print_prefix_stats()

    scheduler.print_batch_stats()

    # Cached blocks persist until explicitly evicted.

    assert (
        engine.pool.manager.num_used_blocks > 0
    )

    scheduler.clear_prefix_cache()

    assert (
        engine.pool.manager.num_free_blocks
        == engine.pool.num_blocks
    )

    print("Prefix caching with batched decode: PASS")
    print("Cache cleanup: PASS")


def main():

    engine = MiniQwen(
        backend="cuda",
        cache_mode="paged_cuda",
        max_seq_len=1024,
        block_size=16,
    )

    test_model(engine)

    test_scheduler(engine)

    print("\nAll Prefix Model tests: PASS")


if __name__ == "__main__":
    main()
