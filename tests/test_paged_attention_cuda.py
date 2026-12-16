import math

import torch
import torch.nn.functional as F

from miniinfer.kernels.paged_attention import (
    paged_attention,
    load_extension,
)


@torch.inference_mode()
def main():

    torch.manual_seed(42)

    load_extension()

    block_size = 16
    num_blocks = 160
    num_heads = 14
    num_kv_heads = 2
    head_dim = 64

    shape = (
        num_blocks,
        block_size,
        num_kv_heads,
        head_dim,
    )

    key_cache = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float16,
    )

    value_cache = torch.randn_like(
        key_cache
    )

    # Random physical block order.
    # Logical blocks are intentionally non-contiguous.

    physical_blocks = torch.randperm(
        num_blocks,
        device="cuda",
    )

    print("\n========== PagedAttention CUDA Test ==========")

    for length in [
        1, 15, 16, 17,
        128, 512, 1024, 2048,
    ]:

        required = math.ceil(
            length / block_size
        )

        table = physical_blocks[
            :required
        ].to(torch.int32).contiguous()

        q = torch.randn(
            (1, num_heads, 1, head_dim),
            device="cuda",
            dtype=torch.float16,
        )

        # -------------------------------
        # CUDA Kernel
        # -------------------------------

        actual = paged_attention(
            q,
            key_cache,
            value_cache,
            table,
            length,
        )

        # -------------------------------
        # PyTorch Reference
        # -------------------------------

        positions = torch.arange(
            length,
            device="cuda",
        )

        blocks = table.long()[
            positions // block_size
        ]

        offsets = positions % block_size

        k = key_cache[
            blocks,
            offsets,
        ].transpose(0, 1).unsqueeze(0)

        v = value_cache[
            blocks,
            offsets,
        ].transpose(0, 1).unsqueeze(0)

        groups = num_heads // num_kv_heads

        k = k.repeat_interleave(
            groups,
            dim=1,
        ).float()

        v = v.repeat_interleave(
            groups,
            dim=1,
        ).float()

        scores = (
            q.float()
            @ k.transpose(-1, -2)
        ) / math.sqrt(head_dim)

        expected = (
            torch.softmax(scores, dim=-1)
            @ v
        ).half()

        # -------------------------------
        # Correctness
        # -------------------------------

        max_error = (
            actual.float()
            - expected.float()
        ).abs().max().item()

        cosine = F.cosine_similarity(
            actual.float().flatten(),
            expected.float().flatten(),
            dim=0,
        ).item()

        torch.testing.assert_close(
            actual,
            expected,
            atol=2e-3,
            rtol=2e-3,
        )

        assert cosine > 0.9999

        print(
            f"Context={length:4d} | "
            f"Max Error={max_error:.8f} | "
            f"Cosine={cosine:.8f} | PASS"
        )

    print("\nAll PagedAttention CUDA tests: PASS")


if __name__ == "__main__":
    main()
