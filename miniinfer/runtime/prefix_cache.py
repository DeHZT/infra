import hashlib
import struct

from dataclasses import dataclass


@dataclass(frozen=True)
class PrefixMatch:
    block_ids: tuple
    num_blocks: int
    num_tokens: int


class PrefixCacheIndex:

    VERSION = b"MiniInferenceLab-Prefix-v1"

    def __init__(self):
        # Hash -> Physical KV Block ID
        self.cache = {}

    def build_hashes(
        self,
        token_ids,
        block_size,
        namespace,
    ):

        if block_size <= 0:
            raise ValueError("block_size must be positive")

        if not namespace:
            raise ValueError("namespace cannot be empty")

        tokens = [int(x) for x in token_ids]

        if any(
            x < 0 or x > 0x7FFFFFFFFFFFFFFF
            for x in tokens
        ):
            raise ValueError("Invalid token ID")

        namespace_bytes = namespace.encode("utf-8")

        parent = hashlib.sha256(
            self.VERSION
            + struct.pack("<I", len(namespace_bytes))
            + namespace_bytes
        ).digest()

        hashes = []

        # 只缓存完整 Block
        full_blocks = len(tokens) // block_size

        for i in range(full_blocks):

            start = i * block_size
            end = start + block_size

            block = tokens[start:end]

            payload = (
                parent
                + struct.pack("<I", block_size)
                + struct.pack(
                    f"<{block_size}q",
                    *block
                )
            )

            parent = hashlib.sha256(
                payload
            ).digest()

            hashes.append(parent.hex())

        return hashes

    def insert(
        self,
        token_ids,
        block_ids,
        block_size,
        namespace,
    ):

        hashes = self.build_hashes(
            token_ids,
            block_size,
            namespace,
        )

        if len(block_ids) < len(hashes):
            raise ValueError(
                "Not enough physical block IDs"
            )

        mappings = list(
            zip(hashes, map(int, block_ids))
        )

        # 先检查所有映射，避免冲突时部分写入
        for key, block_id in mappings:

            if block_id < 0:
                raise ValueError("Invalid block ID")

            existing = self.cache.get(key)

            if (
                existing is not None
                and existing != block_id
            ):
                raise ValueError(
                    "Prefix already mapped to another block"
                )

        inserted = []

        for key, block_id in mappings:

            if key not in self.cache:

                self.cache[key] = block_id

                inserted.append(key)

        return inserted

    def lookup(
        self,
        token_ids,
        block_size,
        namespace,
    ):

        hashes = self.build_hashes(
            token_ids,
            block_size,
            namespace,
        )

        matched_blocks = []

        for key in hashes:

            block_id = self.cache.get(key)

            if block_id is None:
                break

            matched_blocks.append(block_id)

        return PrefixMatch(
            block_ids=tuple(matched_blocks),
            num_blocks=len(matched_blocks),
            num_tokens=len(matched_blocks) * block_size,
        )

    def remove(self, key):

        return self.cache.pop(
            key,
            None,
        )

    def clear(self):

        self.cache.clear()

    def __len__(self):

        return len(self.cache)
