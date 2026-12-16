import torch

from miniinfer.runtime.block_manager import BlockManager


class KVCachePool:
    """
    GPU paged KV Cache pool.

    Storage layout:
    [layers, blocks, block_size, kv_heads, head_dim]
    """

    def __init__(
        self,
        num_layers=24,
        num_blocks=256,
        block_size=16,
        num_kv_heads=2,
        head_dim=64,
        dtype=torch.float16,
        device="cuda",
    ):

        if min(
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
        ) <= 0:
            raise ValueError("Invalid cache configuration")

        self.num_layers = num_layers
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.dtype = dtype

        # Physical block metadata
        self.manager = BlockManager(
            num_blocks=num_blocks,
            block_size=block_size,
        )

        # request_id -> valid token count per layer
        self.valid_lengths = {}

        shape = (
            num_layers,
            num_blocks,
            block_size,
            num_kv_heads,
            head_dim,
        )

        # Allocate the entire GPU cache pool
        self.k_cache = torch.empty(
            shape,
            dtype=dtype,
            device=device,
        )

        self.v_cache = torch.empty(
            shape,
            dtype=dtype,
            device=device,
        )

        self.device = self.k_cache.device

    # =====================================
    # 1. Allocate physical blocks
    # =====================================

    def reserve(self, request_id, total_tokens):

        if total_tokens <= 0:
            raise ValueError("total_tokens must be positive")

        table = self.manager.allocate(
            request_id,
            total_tokens,
        )

        if request_id not in self.valid_lengths:

            self.valid_lengths[request_id] = [
                0 for _ in range(self.num_layers)
            ]

        return table

    # =====================================
    # 2. Get block table
    # =====================================

    def get_block_table(self, request_id):

        return self.manager.get_block_table(
            request_id
        )

    # =====================================
    # 3. Logical token -> physical address
    # =====================================

    def _get_indices(
        self,
        request_id,
        start,
        length,
    ):

        table = self.get_block_table(
            request_id
        )

        if start < 0 or length <= 0:
            raise ValueError("Invalid token range")

        end = start + length

        capacity = len(table) * self.block_size

        if end > capacity:
            raise IndexError(
                f"Cache overflow: {end} > {capacity}"
            )

        positions = torch.arange(
            start,
            end,
            device=self.device,
            dtype=torch.long,
        )

        block_table = torch.tensor(
            table,
            device=self.device,
            dtype=torch.long,
        )

        logical_blocks = positions // self.block_size

        offsets = positions % self.block_size

        physical_blocks = block_table[
            logical_blocks
        ]

        return physical_blocks, offsets

    # =====================================
    # 4. Write K/V into physical blocks
    # =====================================

    @torch.inference_mode()
    def write(
        self,
        layer_id,
        request_id,
        start,
        k,
        v,
    ):

        if not 0 <= layer_id < self.num_layers:
            raise IndexError("Invalid layer ID")

        if request_id not in self.valid_lengths:
            raise KeyError("Request has not been reserved")

        if k.shape != v.shape or k.ndim != 4:
            raise ValueError("Invalid K/V shapes")

        # Expected input:
        # [1, kv_heads, tokens, head_dim]

        B, H, L, D = k.shape

        if (
            B != 1
            or H != self.num_kv_heads
            or D != self.head_dim
            or L <= 0
        ):
            raise ValueError("Invalid K/V dimensions")

        if k.device != self.device or v.device != self.device:
            raise ValueError("Invalid K/V device")

        if k.dtype != self.dtype or v.dtype != self.dtype:
            raise ValueError("Invalid K/V dtype")

        current_length = self.valid_lengths[
            request_id
        ][layer_id]

        if start != current_length:
            raise ValueError(
                f"Expected position {current_length}, got {start}"
            )

        blocks, offsets = self._get_indices(
            request_id,
            start,
            L,
        )

        # Convert [1, H, L, D] -> [L, H, D]

        k_values = k[0].transpose(0, 1)

        v_values = v[0].transpose(0, 1)

        # Indexed write into non-contiguous blocks

        self.k_cache[
            layer_id, blocks, offsets
        ] = k_values

        self.v_cache[
            layer_id, blocks, offsets
        ] = v_values

        self.valid_lengths[
            request_id
        ][layer_id] = start + L

    # =====================================
    # 5. Read logical K/V sequence
    # =====================================

    @torch.inference_mode()
    def read(
        self,
        layer_id,
        request_id,
        length=None,
    ):

        if not 0 <= layer_id < self.num_layers:
            raise IndexError("Invalid layer ID")

        if request_id not in self.valid_lengths:
            raise KeyError("Unknown request")

        valid_length = self.valid_lengths[
            request_id
        ][layer_id]

        if length is None:
            length = valid_length

        if length < 0 or length > valid_length:
            raise ValueError(
                "Attempted to read unwritten cache"
            )

        if length == 0:
            empty = self.k_cache.new_empty(
                (1, self.num_kv_heads, 0, self.head_dim)
            )
            return empty, torch.empty_like(empty)

        blocks, offsets = self._get_indices(
            request_id,
            0,
            length,
        )

        k = self.k_cache[
            layer_id, blocks, offsets
        ]

        v = self.v_cache[
            layer_id, blocks, offsets
        ]

        # [L, H, D] -> [1, H, L, D]

        k = k.transpose(0, 1).unsqueeze(0)

        v = v.transpose(0, 1).unsqueeze(0)

        return k, v

    # =====================================
    # 6. Release request
    # =====================================

    def free_request(self, request_id):

        self.manager.free_request(
            request_id
        )

        self.valid_lengths.pop(
            request_id,
            None,
        )

    # =====================================
    # 7. Memory statistics
    # =====================================

    def memory_mib(self):

        total_bytes = (
            self.k_cache.numel()
            * self.k_cache.element_size()
            + self.v_cache.numel()
            * self.v_cache.element_size()
        )

        return total_bytes / 1024**2

    def print_status(self):

        print("\n========== GPU KVCachePool ==========")

        print("Device:", self.device)

        print("Layers:", self.num_layers)

        print("Block size:", self.block_size)

        print("Total blocks:", self.num_blocks)

        print(
            "Used blocks:",
            self.manager.num_used_blocks,
        )

        print(
            "Free blocks:",
            self.manager.num_free_blocks,
        )

        print(
            f"Pool memory: {self.memory_mib():.2f} MiB"
        )

        print("Block tables:")

        for request_id in self.valid_lengths:

            print(
                f"  {request_id}: "
                f"{self.get_block_table(request_id)}"
            )
