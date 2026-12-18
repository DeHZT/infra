from collections import OrderedDict

from miniinfer.runtime.prefix_cache import PrefixCacheIndex


class PrefixCacheManager:

    def __init__(
        self,
        pool,
        namespace="qwen-fp16",
        max_cached_blocks=128,
    ):

        if max_cached_blocks < 0:
            raise ValueError("Invalid cache limit")

        self.pool = pool
        self.manager = pool.manager
        self.block_size = pool.block_size

        self.namespace = namespace

        self.max_cached_blocks = min(
            max_cached_blocks,
            pool.num_blocks,
        )

        self.index = PrefixCacheIndex()

        self.lru = OrderedDict()

        # Track parent hashes to avoid orphaned prefixes.
        self.parents = {}

        self.evictions = 0

    # =====================================
    # Prefix Lookup
    # =====================================

    def lookup(self, token_ids):

        # Keep at least one prompt token uncomputed.
        # The final token is needed to produce logits.

        return self.index.lookup(
            token_ids[:-1],
            self.block_size,
            self.namespace,
        )

    def _touch(self, key):

        self.lru[key] = None
        self.lru.move_to_end(key)

    # =====================================
    # Eviction
    # =====================================

    def _remove_entry(self, key):

        block_id = self.index.remove(key)

        self.lru.pop(key, None)
        self.parents.pop(key, None)

        if block_id is not None:

            self.manager.unpin(block_id)

            self.evictions += 1

    def _subtree(self, root):

        result = {root}

        while True:

            old_size = len(result)

            for key, parent in self.parents.items():

                if parent in result:
                    result.add(key)

            if len(result) == old_size:
                return result

    def evict_one(self, protected=()):

        protected = set(protected)

        for key in list(self.lru):

            block_id = self.index.cache[key]

            owners = self.manager.block_owners.get(
                block_id, set()
            )

            if owners:
                continue

            subtree = self._subtree(key)

            if subtree & protected:
                continue

            # Remove descendants as well, so the
            # remaining prefix index is reachable.

            for victim in list(self.lru):

                if victim in subtree:
                    self._remove_entry(victim)

            return True

        return False

    # =====================================
    # Acquire Shared Prefix
    # =====================================

    def acquire(
        self,
        request_id,
        token_ids,
        total_tokens,
    ):

        if not token_ids:
            raise ValueError("Empty prompt")

        if total_tokens < len(token_ids):
            raise ValueError("Invalid total token count")

        if request_id in self.pool.valid_lengths:
            raise ValueError("Request already exists")

        required_blocks = (
            total_tokens + self.block_size - 1
        ) // self.block_size

        if required_blocks > self.pool.num_blocks:
            raise MemoryError(
                "Request exceeds entire cache pool"
            )

        match = self.lookup(token_ids)

        shared_blocks = list(match.block_ids)

        # Attach first, protecting the matched blocks
        # from eviction during admission.

        self.manager.attach_prefix(
            request_id,
            shared_blocks,
        )

        additional = (
            required_blocks - len(shared_blocks)
        )

        try:

            while (
                additional
                > self.manager.num_free_blocks
            ):

                if not self.evict_one():

                    self.pool.free_request(
                        request_id
                    )

                    return None

            self.pool.reserve(
                request_id,
                total_tokens,
            )

            # Every transformer layer already contains
            # the cached prefix's K/V values.

            self.pool.valid_lengths[request_id] = [
                match.num_tokens
                for _ in range(self.pool.num_layers)
            ]

        except Exception:

            self.pool.free_request(request_id)

            raise

        hashes = self.index.build_hashes(
            token_ids[:-1],
            self.block_size,
            self.namespace,
        )

        for key in hashes[:match.num_blocks]:
            self._touch(key)

        return match.num_tokens

    # =====================================
    # Publish Computed Prefix
    # =====================================

    def publish(self, request_id, token_ids):

        if self.max_cached_blocks == 0:
            return 0

        valid_lengths = self.pool.valid_lengths[
            request_id
        ]

        if min(valid_lengths) < len(token_ids):
            raise ValueError(
                "Cannot cache unwritten KV data"
            )

        hashes = self.index.build_hashes(
            token_ids,
            self.block_size,
            self.namespace,
        )

        table = self.pool.get_block_table(
            request_id
        )

        if len(table) < len(hashes):
            raise RuntimeError("Invalid block table")

        inserted = 0
        protected = set()

        for i, key in enumerate(hashes):

            if key in self.index.cache:

                # Keep the existing canonical block
                # for an identical prefix.

                self._touch(key)

                protected.add(key)

                continue

            while (
                len(self.index)
                >= self.max_cached_blocks
            ):

                if not self.evict_one(protected):
                    return inserted

            block_id = table[i]

            self.manager.pin(block_id)

            self.index.cache[key] = block_id

            self.parents[key] = (
                hashes[i - 1] if i > 0 else None
            )

            self._touch(key)

            protected.add(key)

            inserted += 1

        return inserted

    # =====================================
    # Cache Lifecycle
    # =====================================

    def clear(self):

        for key, block_id in list(
            self.index.cache.items()
        ):

            self.manager.unpin(block_id)

        self.index.clear()
        self.lru.clear()
        self.parents.clear()

    @property
    def cached_blocks(self):
        return len(self.index)

    def print_status(self):

        print("\n========== Prefix Cache ==========")

        print("Cached blocks:", self.cached_blocks)

        print("Evictions:", self.evictions)

        print(
            "Free physical blocks:",
            self.manager.num_free_blocks,
        )

        print(
            "Used physical blocks:",
            self.manager.num_used_blocks,
        )
