class BlockManager:

    def __init__(self, num_blocks, block_size):

        if num_blocks <= 0 or block_size <= 0:
            raise ValueError("Invalid block configuration")

        self.num_blocks = num_blocks
        self.block_size = block_size

        self.free_blocks = list(
            range(num_blocks - 1, -1, -1)
        )

        # Request ID -> physical block IDs
        self.block_tables = {}

        # Physical block ID -> set of request IDs
        self.block_owners = {}

        # References held by the prefix cache
        self.cache_refs = [0] * num_blocks

    @property
    def num_free_blocks(self):
        return len(self.free_blocks)

    @property
    def num_used_blocks(self):
        return self.num_blocks - self.num_free_blocks

    def ref_count(self, block_id):

        if not 0 <= block_id < self.num_blocks:
            raise IndexError("Invalid block ID")

        owners = self.block_owners.get(
            block_id, set()
        )

        return len(owners) + self.cache_refs[block_id]

    # =====================================
    # Allocation
    # =====================================

    def allocate_blocks(self, request_id, num_blocks):

        if num_blocks < 0:
            raise ValueError("Invalid block count")

        if num_blocks > self.num_free_blocks:
            raise MemoryError(
                "Not enough free physical blocks"
            )

        if num_blocks == 0:
            return []

        table = self.block_tables.setdefault(
            request_id, []
        )

        allocated = []

        for _ in range(num_blocks):

            block_id = self.free_blocks.pop()

            self.block_owners[block_id] = {
                request_id
            }

            table.append(block_id)
            allocated.append(block_id)

        return allocated

    def allocate(self, request_id, num_tokens):

        if num_tokens < 0:
            raise ValueError("Invalid token count")

        required = (
            num_tokens + self.block_size - 1
        ) // self.block_size

        current = len(
            self.block_tables.get(request_id, [])
        )

        if required > current:

            self.allocate_blocks(
                request_id,
                required - current,
            )

        return self.get_block_table(request_id)

    # =====================================
    # Prefix Cache References
    # =====================================

    def pin(self, block_id):

        if self.ref_count(block_id) == 0:
            raise ValueError("Cannot pin a free block")

        self.cache_refs[block_id] += 1

    def unpin(self, block_id):

        self.ref_count(block_id)

        if self.cache_refs[block_id] <= 0:
            raise ValueError("Block is not pinned")

        self.cache_refs[block_id] -= 1

        self._release_if_unused(block_id)

    # =====================================
    # Shared Prefix
    # =====================================

    def attach_prefix(self, request_id, block_ids):

        if request_id in self.block_tables:
            raise ValueError(
                "Request already has physical blocks"
            )

        blocks = list(block_ids)

        if len(set(blocks)) != len(blocks):
            raise ValueError("Duplicate prefix blocks")

        # Validate everything before changing state.

        for block_id in blocks:

            self.ref_count(block_id)

            if self.cache_refs[block_id] <= 0:
                raise ValueError(
                    "Only pinned prefix blocks can be shared"
                )

        if not blocks:
            return

        self.block_tables[request_id] = blocks

        for block_id in blocks:

            self.block_owners.setdefault(
                block_id, set()
            ).add(request_id)

    # =====================================
    # Address Mapping
    # =====================================

    def get_block_table(self, request_id):

        return list(
            self.block_tables.get(request_id, [])
        )

    def get_physical_block(
        self,
        request_id,
        token_position,
    ):

        if token_position < 0:
            raise ValueError("Invalid token position")

        logical, offset = divmod(
            token_position,
            self.block_size,
        )

        table = self.get_block_table(request_id)

        if logical >= len(table):
            raise IndexError(
                "Token position has not been allocated"
            )

        return table[logical], offset

    # =====================================
    # Release
    # =====================================

    def _release_if_unused(self, block_id):

        if self.ref_count(block_id) == 0:

            self.block_owners.pop(
                block_id, None
            )

            self.free_blocks.append(block_id)

    def free(self, block_id):

        self.ref_count(block_id)

        owners = self.block_owners.get(
            block_id, set()
        )

        if len(owners) != 1:
            raise ValueError(
                "Block must have exactly one request owner"
            )

        request_id = next(iter(owners))

        table = self.block_tables[request_id]

        if table[-1] != block_id:
            raise ValueError(
                "Only the last logical block can be freed"
            )

        table.pop()
        owners.remove(request_id)

        if not table:
            del self.block_tables[request_id]

        self._release_if_unused(block_id)

    def free_request(self, request_id):

        table = self.block_tables.pop(
            request_id, []
        )

        for block_id in table:

            self.block_owners[block_id].remove(
                request_id
            )

            self._release_if_unused(block_id)

    # =====================================
    # Debug Statistics
    # =====================================

    def print_status(self):

        print("\n========== BlockManager ==========")

        print("Total blocks:", self.num_blocks)
        print("Block size:", self.block_size)
        print("Free blocks:", self.num_free_blocks)
        print("Used blocks:", self.num_used_blocks)

        for request_id, table in self.block_tables.items():

            print(
                f"Request {request_id}: {table}"
            )

        print("Pinned blocks:")

        for block_id, count in enumerate(
            self.cache_refs
        ):

            if count > 0:

                print(
                    f"Block {block_id}: "
                    f"ref_count={self.ref_count(block_id)}"
                )
