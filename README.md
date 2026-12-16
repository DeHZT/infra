# Mini-InferenceLab v0.2.0

A lightweight LLM inference engine built from scratch
for learning and experimenting with AI Infrastructure.

## Project Overview

Mini-InferenceLab is a learning-oriented inference system
that explores CUDA kernel optimization, model quantization,
and LLM inference runtime engineering.

## Features

### CUDA Kernel Library
- Parallel Reduce
- Warp Shuffle Reduction
- CUDA Softmax
- CUDA RMSNorm
- Tiled GEMM

### LLM Inference Engine
- Qwen2.5-0.5B-Instruct
- Transformer Forward
- Grouped Query Attention (GQA)
- Rotary Position Embedding (RoPE)
- SwiGLU
- Prefill and Decode
- KV Cache

### Quantization
- Group-wise INT8 Quantization
- Group-wise INT4 Quantization
- INT4 Weight Packing
- Fused Quantized GEMV

### Benchmark
- Kernel Latency
- TTFT
- TPOT
- Token Throughput
- GPU Memory Usage

## Hardware

Development and experiments:
- NVIDIA RTX 3060 Laptop GPU
- CUDA 12.4 Toolkit
- Python 3.10

## Project Status

Experimental. Features and performance are under active development.

## Roadmap

- [x] CUDA Kernel Library
- [x] Basic Transformer Inference
- [x] INT8 / INT4 Weight Quantization
- [x] Fused Quantized GEMV
- [x] Preallocated KV Cache
- [x] PagedAttention
- [ ] Continuous Batching
- [ ] FlashAttention
- [ ] Speculative Decoding
- [ ] Tensor Parallelism
- [ ] OpenAI-Compatible API

## Disclaimer

This project is intended for educational and research purposes.
It is not yet a production-ready inference engine.
