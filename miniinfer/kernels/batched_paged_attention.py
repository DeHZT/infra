from functools import lru_cache
from pathlib import Path

from torch.utils.cpp_extension import load


@lru_cache(maxsize=1)
def load_extension():

    source = (
        Path(__file__).resolve().parent
        / "cuda"
        / "batched_paged_attention.cu"
    )

    return load(
        name="miniinfer_batched_paged_attention",
        sources=[str(source)],
        extra_cuda_cflags=[
            "-O3",
            "-lineinfo",
        ],
        with_cuda=True,
        verbose=True,
    )


def batched_paged_attention(
    q,
    k,
    v,
    block_tables,
    lengths,
    max_seq_len,
):

    return load_extension().batched_paged_attention(
        q.contiguous(),
        k,
        v,
        block_tables,
        lengths,
        max_seq_len,
    )
