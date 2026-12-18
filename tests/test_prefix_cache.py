from miniinfer.runtime.prefix_cache import PrefixCacheIndex


def test_identical_prefix():

    cache = PrefixCacheIndex()

    tokens = [1, 2, 3, 4, 5, 6, 7, 8]

    cache.insert(
        tokens,
        [10, 11],
        block_size=4,
        namespace="qwen-fp16",
    )

    result = cache.lookup(
        tokens,
        block_size=4,
        namespace="qwen-fp16",
    )

    assert result.block_ids == (10, 11)
    assert result.num_tokens == 8

    print("Identical prefix: PASS")


def test_partial_block():

    cache = PrefixCacheIndex()

    tokens = [1, 2, 3, 4, 5, 6]

    hashes = cache.build_hashes(
        tokens,
        4,
        "qwen-fp16",
    )

    assert len(hashes) == 1

    print("Partial block exclusion: PASS")


def test_different_namespace():

    cache = PrefixCacheIndex()

    tokens = [1, 2, 3, 4]

    cache.insert(
        tokens,
        [10],
        4,
        "qwen-fp16",
    )

    result = cache.lookup(
        tokens,
        4,
        "qwen-int8",
    )

    assert result.num_blocks == 0

    print("Namespace isolation: PASS")


def test_changed_suffix():

    cache = PrefixCacheIndex()

    original = [
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
    ]

    modified = [
        1, 2, 3, 4,
        5, 6, 7, 8,
        99, 10, 11, 12,
    ]

    cache.insert(
        original,
        [10, 11, 12],
        4,
        "qwen-fp16",
    )

    result = cache.lookup(
        modified,
        4,
        "qwen-fp16",
    )

    assert result.block_ids == (10, 11)

    print("Longest prefix matching: PASS")


def test_changed_middle_block():

    cache = PrefixCacheIndex()

    original = [
        1, 2, 3, 4,
        5, 6, 7, 8,
    ]

    modified = [
        1, 2, 3, 4,
        5, 6, 7, 99,
    ]

    cache.insert(
        original,
        [10, 11],
        4,
        "qwen-fp16",
    )

    result = cache.lookup(
        modified,
        4,
        "qwen-fp16",
    )

    assert result.block_ids == (10,)

    print("Chained hash validation: PASS")


def test_duplicate_insert_protection():

    cache = PrefixCacheIndex()

    tokens = [1, 2, 3, 4]

    cache.insert(
        tokens,
        [10],
        4,
        "qwen",
    )

    try:

        cache.insert(
            tokens,
            [20],
            4,
            "qwen",
        )

    except ValueError:

        assert cache.lookup(
            tokens,
            4,
            "qwen",
        ).block_ids == (10,)

        print("Duplicate insert protection: PASS")

    else:

        raise AssertionError(
            "Conflicting mapping was accepted"
        )


def main():

    test_identical_prefix()

    test_partial_block()

    test_different_namespace()

    test_changed_suffix()

    test_changed_middle_block()

    test_duplicate_insert_protection()

    print("\nAll Prefix Cache Index tests: PASS")


if __name__ == "__main__":
    main()
