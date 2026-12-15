# Architecture

Mini-InferenceLab is organized into six learning modules:

1. CUDA kernels — low-level compute and memory behavior.
2. Quantization — low-bit representation and matrix multiplication.
3. KV cache — sequence-state storage and block allocation.
4. Inference scheduler — prefill/decode and request batching.
5. vLLM integration — production-engine experiments and benchmarking.
6. Distributed inference — TP/PP/DP/DCP resource and deployment analysis.

The project uses two kinds of work:
- Inspectable mini-implementations for learning core mechanisms.
- Framework-backed experiments for comparison with PyTorch and vLLM.

The mini-implementations are not intended to replace production frameworks.
