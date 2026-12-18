import torch

from miniinfer.runtime.kv_cache_pool import KVCachePool

from miniinfer.runtime.prefix_cache_manager import (
    PrefixCacheManager,
)


@torch.inference_mode()
def main():

    torch.manual_seed(42)

    pool = KVCachePool(
        num_layers=2,
        num_blocks=4,
        block_size=4,
        num_kv_heads=2,
        head_dim=8,
    )

    cache = PrefixCacheManager(
        pool,
        max_cached_blocks=4,
    )

    manager = pool.manager

    tokens_a = [
        1, 2, 3, 4,
        5, 6, 7, 8,
        9,
    ]

    tokens_b = [
        1, 2, 3, 4,
        5, 6, 7, 8,
        99,
    ]

    # =====================================
    # 1. Cold Prefix
    # =====================================

    matched = cache.acquire(
        "A", tokens_a, 9
    )

    assert matched == 0

    references = []

    for layer_id in range(pool.num_layers):

        k = torch.randn(
            (1, 2, 9, 8),
            device=pool.device,
            dtype=pool.dtype,
        )

        v = torch.randn_like(k)

        pool.write(
            layer_id, "A", 0, k, v
        )

        references.append((k, v))

    assert cache.publish("A", tokens_a) == 2

    table_a = pool.get_block_table("A")

    assert table_a == [0, 1, 2]

    assert manager.ref_count(0) == 2

    print("Cold prefix publication: PASS")

    # =====================================
    # 2. Shared Prefix
    # =====================================

    matched = cache.acquire(
        "B", tokens_b, 9
    )

    assert matched == 8

    table_b = pool.get_block_table("B")

    assert table_b == [0, 1, 3]

    assert manager.ref_count(0) == 3

    assert manager.ref_count(1) == 3

    assert manager.num_used_blocks == 4

    print("Physical prefix sharing: PASS")
    print("A block table:", table_a)
    print("B block table:", table_b)

    for layer_id, (k, v) in enumerate(
        references
    ):

        actual_k, actual_v = pool.read(
            layer_id, "B"
        )

        assert torch.equal(
            actual_k, k[:, :, :8, :]
        )

        assert torch.equal(
            actual_v, v[:, :, :8, :]
        )

    print("Shared GPU KV values: PASS")

    # =====================================
    # 3. Independent Suffix
    # =====================================

    for layer_id, (k, v) in enumerate(
        references
    ):

        suffix_k = torch.ones_like(
            k[:, :, :1, :]
        )

        suffix_v = torch.zeros_like(
            v[:, :, :1, :]
        )

        pool.write(
            layer_id,
            "B",
            8,
            suffix_k,
            suffix_v,
        )

        actual_k, actual_v = pool.read(
            layer_id, "A"
        )

        assert torch.equal(actual_k, k)
        assert torch.equal(actual_v, v)

    print("Independent suffix isolation: PASS")

    # =====================================
    # 4. Capacity Pressure
    # =====================================

    assert cache.acquire(
        "blocked", [90], 1
    ) is None

    assert "blocked" not in pool.valid_lengths

    assert manager.num_used_blocks == 4

    print("Active block eviction protection: PASS")

    # =====================================
    # 5. Release A
    # =====================================

    pool.free_request("A")

    assert manager.ref_count(0) == 2

    assert manager.num_used_blocks == 3

    for layer_id, (k, v) in enumerate(
        references
    ):

        actual_k, actual_v = pool.read(
            layer_id, "B", length=8
        )

        assert torch.equal(
            actual_k, k[:, :, :8, :]
        )

        assert torch.equal(
            actual_v, v[:, :, :8, :]
        )

    print("Shared blocks survive request release: PASS")

    # =====================================
    # 6. Cache Retention
    # =====================================

    pool.free_request("B")

    assert manager.ref_count(0) == 1

    assert manager.num_used_blocks == 2

    # An identical eight-token prompt must still
    # compute its final block to obtain logits.

    match = cache.lookup(tokens_a[:8])

    assert match.num_tokens == 4

    print("Cache retained after all requests finish: PASS")
    print("Final prompt token protection: PASS")

    # =====================================
    # 7. Eviction Under Memory Pressure
    # =====================================

    matched = cache.acquire(
        "C", [77] * 16, 16
    )

    assert matched == 0

    assert cache.cached_blocks == 0

    assert manager.num_used_blocks == 4

    assert cache.evictions == 2

    pool.free_request("C")

    cache.clear()

    assert manager.num_free_blocks == 4

    assert all(
        manager.ref_count(i) == 0
        for i in range(4)
    )

    print("Prefix eviction: PASS")
    print("All physical blocks reclaimed: PASS")

    torch.cuda.synchronize()

    print("\nAll Prefix Cache Manager tests: PASS")


if __name__ == "__main__":
    main()
