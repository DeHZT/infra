import torch

from miniinfer.runtime.kv_cache_pool import KVCachePool


def make_kv(length):

    shape = (1, 2, length, 64)

    k = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float16,
    )

    v = torch.randn_like(k)

    return k, v


@torch.inference_mode()
def main():

    torch.manual_seed(42)

    pool = KVCachePool(
        num_layers=24,
        num_blocks=256,
        block_size=16,
        num_kv_heads=2,
        head_dim=64,
    )

    pointers = (
        pool.k_cache.data_ptr(),
        pool.v_cache.data_ptr(),
    )

    assert pool.memory_mib() == 48.0

    print("GPU memory allocation: PASS")

    # =====================================
    # Test 1: Non-contiguous blocks
    # =====================================

    pool.reserve("A", 16)
    pool.reserve("B", 16)

    pool.reserve("A", 35)

    table_a = pool.get_block_table("A")
    table_b = pool.get_block_table("B")

    assert table_a == [0, 2, 3]
    assert table_b == [1]

    print("Non-contiguous block allocation: PASS")

    # =====================================
    # Test 2: Write across block boundaries
    # =====================================

    k1, v1 = make_kv(16)
    k2, v2 = make_kv(19)

    pool.write(0, "A", 0, k1, v1)
    pool.write(0, "A", 16, k2, v2)

    expected_k = torch.cat(
        [k1, k2],
        dim=2,
    )

    expected_v = torch.cat(
        [v1, v2],
        dim=2,
    )

    actual_k, actual_v = pool.read(0, "A")

    assert torch.equal(actual_k, expected_k)
    assert torch.equal(actual_v, expected_v)

    print("Cross-block K/V read and write: PASS")

    # =====================================
    # Test 3: Request isolation
    # =====================================

    kb, vb = make_kv(16)

    pool.write(0, "B", 0, kb, vb)

    read_kb, read_vb = pool.read(0, "B")

    assert torch.equal(read_kb, kb)
    assert torch.equal(read_vb, vb)

    actual_k, actual_v = pool.read(0, "A")

    assert torch.equal(actual_k, expected_k)
    assert torch.equal(actual_v, expected_v)

    print("Multi-request isolation: PASS")

    # =====================================
    # Test 4: Layer isolation
    # =====================================

    kl, vl = make_kv(35)

    pool.write(23, "A", 0, kl, vl)

    read_kl, read_vl = pool.read(23, "A")

    assert torch.equal(read_kl, kl)
    assert torch.equal(read_vl, vl)

    actual_k, actual_v = pool.read(0, "A")

    assert torch.equal(actual_k, expected_k)
    assert torch.equal(actual_v, expected_v)

    print("Layer isolation: PASS")

    pool.print_status()

    # =====================================
    # Test 5: Release and reuse blocks
    # =====================================

    pool.free_request("A")

    assert pool.manager.num_free_blocks == 255

    pool.reserve("C", 16)

    table_c = pool.get_block_table("C")

    assert table_c[0] in table_a

    # Reused blocks must not expose old data
    empty_k, empty_v = pool.read(0, "C")

    assert empty_k.shape[2] == 0
    assert empty_v.shape[2] == 0

    kc, vc = make_kv(16)

    pool.write(0, "C", 0, kc, vc)

    read_kc, read_vc = pool.read(0, "C")

    assert torch.equal(read_kc, kc)
    assert torch.equal(read_vc, vc)

    print("Block release and reuse: PASS")

    pool.free_request("B")
    pool.free_request("C")

    assert pool.manager.num_free_blocks == 256

    # =====================================
    # Test 6: Out of capacity
    # =====================================

    try:

        pool.reserve("overflow", 4097)

        raise AssertionError(
            "Expected MemoryError"
        )

    except MemoryError:

        assert pool.manager.num_free_blocks == 256

    print("Cache overflow protection: PASS")

    # =====================================
    # Test 7: Long context and decode
    # =====================================

    for length in [512, 1024, 2048]:

        request_id = f"context_{length}"

        pool.reserve(
            request_id,
            length,
        )

        k, v = make_kv(length)

        pool.write(
            0,
            request_id,
            0,
            k,
            v,
        )

        # Append 32 decode tokens

        for step in range(32):

            position = length + step

            pool.reserve(
                request_id,
                position + 1,
            )

            new_k, new_v = make_kv(1)

            pool.write(
                0,
                request_id,
                position,
                new_k,
                new_v,
            )

            # Reference cache
            k = torch.cat([k, new_k], dim=2)
            v = torch.cat([v, new_v], dim=2)

        actual_k, actual_v = pool.read(
            0,
            request_id,
        )

        assert torch.equal(actual_k, k)
        assert torch.equal(actual_v, v)

        print(
            f"Context {length} + Decode 32: PASS"
        )

    # All three requests remain in the pool

    assert pool.manager.num_used_blocks == 230

    pool.print_status()

    # =====================================
    # Test 8: Stable GPU addresses
    # =====================================

    new_pointers = (
        pool.k_cache.data_ptr(),
        pool.v_cache.data_ptr(),
    )

    assert pointers == new_pointers

    print("GPU cache pointer stable: PASS")

    # Release all requests

    for length in [512, 1024, 2048]:

        pool.free_request(
            f"context_{length}"
        )

    assert pool.manager.num_free_blocks == 256

    torch.cuda.synchronize()

    print("\nAll GPU KVCachePool tests: PASS")


if __name__ == "__main__":
    main()
