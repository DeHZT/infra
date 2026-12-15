# Module 01 — CUDA kernels

## Learning objective

Understand the mapping from a tensor operation to GPU threads, blocks, memory transactions, synchronization, and kernel launches.

## First lab: FP32 Reduce

For input vector x, compute `s = sum(x[i])` for all valid indices.

The baseline uses two kernels:
1. Each block reads a grid-stride subset, performs a shared-memory tree reduction, and writes one partial sum.
2. A final block reduces the partial sums.

The implementation supports non-empty CUDA FP32 tensors of arbitrary shape. Non-contiguous input is copied to contiguous storage first.

## Why two stages?

A single CUDA block cannot efficiently process arbitrarily large input. The first stage exposes block-level parallelism; the second stage combines the small partial-sum array.

## Limitations of V1

- Two kernel launches.
- Shared-memory reduction with a barrier at each tree level.
- Scalar loads rather than vectorized loads.
- FP32 only.
- No explicit tuning across block sizes.

## Next optimizations

- V2: warp-shuffle reduction, reducing shared-memory traffic and synchronization.
- V3: vectorized loads and launch-configuration tuning.
- Compare against `torch.sum` and Triton with identical inputs and benchmark methodology.
