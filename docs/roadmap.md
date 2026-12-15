# Development roadmap

## M0 — Repository foundation
- [x] Create package and documentation structure.
- [x] Add environment diagnostics.
- [x] Add first two-stage FP32 CUDA reduction.
- [x] Add correctness tests and CUDA-event benchmark.

## M1 — CUDA kernels
- [ ] Reduce V1: shared-memory tree reduction (current baseline).
- [ ] Reduce V2: warp-shuffle reduction.
- [ ] Reduce V3: vectorized loads and launch-configuration study.
- [ ] GEMM baseline and tiled GEMM.
- [ ] Softmax and numerically stable reduction.
- [ ] RMSNorm and operator fusion.
- [ ] Compare CUDA, Triton, and PyTorch.

## M2 — Quantization
- [ ] Symmetric and asymmetric quantization primitives.
- [ ] INT8 quantize/dequantize and error analysis.
- [ ] Group-wise INT4 weight-only quantization.
- [ ] Quantized GEMM experiments.
- [ ] AWQ model loading and serving comparison.

## M3 — KV cache and attention
- [ ] Contiguous KV cache model.
- [ ] Block allocator and block table.
- [ ] Allocation/free/reuse tests.
- [ ] Fragmentation and utilization simulator.
- [ ] Simplified paged-attention addressing.
- [ ] Block-size and concurrency experiments.

## M4 — Inference scheduling
- [ ] Prefill/decode cost model.
- [ ] Request state machine.
- [ ] Continuous-batching simulator.
- [ ] Chunked-prefill simulation.
- [ ] Prefix-cache experiment.
- [ ] Speculative-decoding acceptance simulator.

## M5 — vLLM integration
- [ ] Reproducible server launch scripts.
- [ ] Benchmark client with fixed prompt/output lengths.
- [ ] TTFT, TPOT, ITL, throughput and VRAM collection.
- [ ] Concurrency sweep and JSON/CSV export.
- [ ] Compare selected configurations with vLLM.

## M6 — Distributed inference
- [ ] Model-weight memory estimator.
- [ ] KV-cache capacity estimator.
- [ ] TP/PP/DP cost model.
- [ ] Deployment configuration planner.
- [ ] Multi-instance validation when hardware is available.
- [ ] DCP and KV replication analysis.

Each module must include concept notes, implementation, correctness tests, benchmark, experiment record, and a short conclusion.
