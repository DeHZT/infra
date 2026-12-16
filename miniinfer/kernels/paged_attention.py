from functools import lru_cache
from pathlib import Path

import torch

from torch.utils.cpp_extension import load


# ========================================
# 1. Load CUDA Extension
# ========================================

@lru_cache(maxsize=1)
def load_extension():

    source = (
        Path(__file__).resolve().parent
        / "cuda"
        / "paged_attention.cu"
    )

    return load(
        name="miniinfer_paged_attention",
        sources=[str(source)],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
        ],
        with_cuda=True,
        verbose=True,
    )


# ========================================
# 2. CUDA Attention Interface
# ========================================

def paged_attention(
    query,
    key_cache,
    value_cache,
    block_table,
    seq_len,
):

    extension = load_extension()

    return extension.paged_attention(
        query.contiguous(),
        key_cache,
        value_cache,
        block_table,
        seq_len,
    )


# ========================================
# 3. Prepare Decode Metadata
# ========================================

def prepare_decode(
    pool,
    request_id,
    position,
    previous=None,
):

    table = tuple(
        pool.get_block_table(request_id)
    )

    logical_block = (
        position // pool.block_size
    )

    offset = (
        position % pool.block_size
    )

    if logical_block >= len(table):
        raise IndexError(
            "Decode position has not been reserved"
        )

    physical_block = table[logical_block]

    # Reuse GPU block table if unchanged.

    if previous is not None and previous[0] == table:

        gpu_table = previous[1]

    else:

        gpu_table = torch.tensor(
            table,
            dtype=torch.int32,
            device=pool.device,
        )

    return (
        table,
        gpu_table,
        physical_block,
        offset,
    )


# ========================================
# 4. Direct Paged Decode
# ========================================

@torch.inference_mode()
def paged_decode(
    pool,
    layer_id,
    request_id,
    position,
    q,
    k,
    v,
    plan,
):

    _, gpu_table, physical, offset = plan

    valid_length = pool.valid_lengths[
        request_id
    ][layer_id]

    if valid_length != position:
        raise ValueError(
            f"Expected cache position {valid_length}, "
            f"got {position}"
        )

    # Directly write one new K/V token.
    # No advanced indexing or history gather.

    pool.k_cache[
        layer_id,
        physical,
        offset,
    ].copy_(
        k[0, :, 0, :]
    )

    pool.v_cache[
        layer_id,
        physical,
        offset,
    ].copy_(
        v[0, :, 0, :]
    )

    # Direct attention over physical blocks.

    output = paged_attention(
        q,
        pool.k_cache[layer_id],
        pool.v_cache[layer_id],
        gpu_table,
        position + 1,
    )

    pool.valid_lengths[
        request_id
    ][layer_id] = position + 1

    return output
