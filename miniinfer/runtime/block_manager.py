import math


class BlockManager:
    """
    Manage physical KV Cache blocks.

    This version manages block metadata only.
    It does not allocate GPU KV tensors yet.
    """

    def __init__(self, num_blocks: int, block_size: int):

        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")

        if block_size <= 0:
            raise ValueError("block_size must be positive")

        self.num_blocks = num_blocks
        self.block_size = block_size

        # Free physical blocks.
        # pop() returns the smallest available block first.
        self.free_blocks = list(
            range(num_blocks - 1, -1, -1)
        )

        # request_id -> physical block list
        self.block_tables = {}

        # physical_block_id -> request_id
        self.block_owners = {}

    # =====================================
    # 1. Basic Statistics
    # =====================================

    @property
    def num_free_blocks(self):
        return len(self.free_blocks)

    @property
    def num_used_blocks(self):
        return self.num_blocks - self.num_free_blocks

    # =====================================
    # 2. Allocate Blocks
    # =====================================

    def allocate_blocks(self, request_id, num_blocks):

        if num_blocks < 0:
            raise ValueError("num_blocks cannot be negative")

        if num_blocks > self.num_free_blocks:
            raise MemoryError(
                f"Not enough free blocks: "
                f"requested={num_blocks}, "
                f"available={self.num_free_blocks}"
            )

        if num_blocks == 0:
            return []

        table = self.block_tables.setdefault(
            request_id, []
        )

        allocated = []

        for _ in range(num_blocks):

            block_id = self.free_blocks.pop()

            table.append(block_id)

            self.block_owners[block_id] = request_id

            allocated.append(block_id)

        return allocated

    # =====================================
    # 3. Allocate by Token Count
    # =====================================

    def allocate(self, request_id, num_tokens):

        if num_tokens < 0:
            raise ValueError("num_tokens cannot be negative")

        required_blocks = math.ceil(
            num_tokens / self.block_size
        )

        current_blocks = len(
            self.block_tables.get(request_id, [])
        )

        additional_blocks = (
            required_blocks - current_blocks
        )

        if additional_blocks > 0:
            self.allocate_blocks(
                request_id,
                additional_blocks,
            )

        return self.get_block_table(request_id)

    # =====================================
    # 4. Get Block Table
    # =====================================

    def get_block_table(self, request_id):

        return list(
            self.block_tables.get(request_id, [])
        )

    # =====================================
    # 5. Map Token Position
    # =====================================

    def get_physical_block(
        self,
        request_id,
        token_position,
    ):

        if token_position < 0:
            raise ValueError(
                "token_position cannot be negative"
            )

        logical_block = (
            token_position // self.block_size
        )

        block_offset = (
            token_position % self.block_size
        )

        table = self.block_tables.get(
            request_id, []
        )

        if logical_block >= len(table):
            raise IndexError(
                f"Token position {token_position} "
                f"has not been allocated"
            )

        physical_block = table[logical_block]

        return physical_block, block_offset

    # =====================================
    # 6. Free One Physical Block
    # =====================================

    def free(self, block_id):

        if block_id not in self.block_owners:
            raise ValueError(
                f"Block {block_id} is not allocated"
            )

        request_id = self.block_owners[block_id]

        table = self.block_tables[request_id]

        # Only free the last logical block.
        # This prevents gaps in the block table.
        if table[-1] != block_id:
            raise ValueError(
                "Only the last logical block can be freed"
            )

        table.pop()

        del self.block_owners[block_id]

        self.free_blocks.append(block_id)

        if not table:
            del self.block_tables[request_id]

    # =====================================
    # 7. Free Entire Request
    # =====================================

    def free_request(self, request_id):

        table = self.block_tables.pop(
            request_id, []
        )

        for block_id in table:

            del self.block_owners[block_id]

            self.free_blocks.append(block_id)

    # =====================================
    # 8. Debug Information
    # =====================================

    def print_status(self):

        print("\n========== BlockManager ==========")

        print("Total blocks:", self.num_blocks)

        print("Block size:", self.block_size)

        print("Free blocks:", self.num_free_blocks)

        print("Used blocks:", self.num_used_blocks)

        print("Block tables:")

        for request_id, table in self.block_tables.items():

            print(
                f"  Request {request_id}: {table}"
            )

        print("==================================\n")
