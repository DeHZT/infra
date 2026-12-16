import argparse
import time

import torch
import torch.nn.functional as F

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)


class MiniQwen:

    def __init__(
        self,
        model_path="Qwen/Qwen2.5-0.5B-Instruct",
        backend="torch",
        max_seq_len=2048,
    ):

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        if backend not in ("torch", "cuda"):
            raise ValueError("backend must be torch or cuda")

        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")

        self.device = "cuda"
        self.dtype = torch.float16
        self.backend = backend
        self.max_seq_len = max_seq_len

        # =====================================
        # 1. Load Model
        # =====================================

        print("Loading model:", model_path)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=self.dtype,
            attn_implementation="eager",
        ).to(self.device).eval()

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path
        )

        self.config = self.model.config

        # =====================================
        # 2. Model Configuration
        # =====================================

        self.h = self.config.num_attention_heads

        self.kv_h = self.config.num_key_value_heads

        self.d = getattr(
            self.config,
            "head_dim",
            self.config.hidden_size // self.h,
        )

        self.groups = self.h // self.kv_h

        if self.h % self.kv_h != 0:
            raise ValueError("Invalid GQA configuration")

        self.eps = self.config.rms_norm_eps

        self.num_layers = len(
            self.model.model.layers
        )

        # =====================================
        # 3. CUDA Operators
        # =====================================

        self.ops = None

        if self.backend == "cuda":

            try:
                import miniinfer_cuda
                self.ops = miniinfer_cuda

            except ImportError as e:

                raise RuntimeError(
                    "Cannot import miniinfer_cuda. "
                    "Build the CUDA extension first."
                ) from e

        # =====================================
        # 4. RoPE
        # =====================================

        theta = getattr(
            self.config,
            "rope_theta",
            10000.0,
        )

        self.inv_freq = 1.0 / (
            theta ** (
                torch.arange(
                    0,
                    self.d,
                    2,
                    device=self.device,
                    dtype=torch.float32,
                ) / self.d
            )
        )

        # =====================================
        # 5. KV Cache Configuration
        # =====================================

        self.cache_mode = "preallocated"

        self.cache = None
        self.k_cache = None
        self.v_cache = None

        self._allocate_preallocated_cache()

        self.reset_cache()

    # =====================================
    # 6. Allocate Preallocated KV Cache
    # =====================================

    def _allocate_preallocated_cache(self):

        self.k_cache = [
            torch.empty(
                (
                    1,
                    self.kv_h,
                    self.max_seq_len,
                    self.d,
                ),
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(self.num_layers)
        ]

        self.v_cache = [
            torch.empty(
                (
                    1,
                    self.kv_h,
                    self.max_seq_len,
                    self.d,
                ),
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(self.num_layers)
        ]

    # =====================================
    # 7. Switch Cache Mode
    # =====================================

    def set_cache_mode(self, mode):

        if mode not in ("dynamic", "preallocated"):

            raise ValueError(
                "mode must be dynamic or preallocated"
            )

        if mode == self.cache_mode:

            self.reset_cache()
            return

        torch.cuda.synchronize()

        # Release old cache references
        self.k_cache = None
        self.v_cache = None
        self.cache = None

        gc_collected = None

        torch.cuda.empty_cache()

        self.cache_mode = mode

        if mode == "dynamic":

            # Each layer initially has no cache
            self.cache = [
                None for _ in range(self.num_layers)
            ]

        else:

            # Allocate fixed-size GPU cache
            self._allocate_preallocated_cache()

        self.reset_cache()

    # =====================================
    # 8. Reset Cache
    # =====================================

    def reset_cache(self):

        if self.cache_mode == "dynamic":

            self.cache = [
                None for _ in range(self.num_layers)
            ]

        # Preallocated mode does not need to
        # clear the entire GPU tensors.

        self.position = 0

    # =====================================
    # 9. Cache Memory Statistics
    # =====================================

    def get_cache_memory_mb(self):

        tensors = []

        if self.cache_mode == "dynamic":

            for item in self.cache:

                if item is not None:
                    tensors.extend(item)

        else:

            tensors = (
                self.k_cache + self.v_cache
            )

        total_bytes = sum(
            tensor.numel() * tensor.element_size()
            for tensor in tensors
        )

        return total_bytes / 1024**2

    # =====================================
    # 10. RMSNorm
    # =====================================

    def rmsnorm(self, x, weight):

        if self.backend == "cuda":

            return self.ops.rmsnorm(
                x.float().contiguous(),
                weight.float().contiguous(),
                self.eps,
            ).to(x.dtype)

        z = x.float()

        z = z * torch.rsqrt(
            z.square().mean(
                dim=-1,
                keepdim=True,
            ) + self.eps
        )

        return z.to(x.dtype) * weight

    # =====================================
    # 11. RoPE
    # =====================================

    def rotate_half(self, x):

        a, b = x.chunk(2, dim=-1)

        return torch.cat(
            (-b, a),
            dim=-1,
        )

    def rope(self, q, k, cos, sin):

        q = (
            q * cos
            + self.rotate_half(q) * sin
        )

        k = (
            k * cos
            + self.rotate_half(k) * sin
        )

        return q, k

    # =====================================
    # 12. Attention + KV Cache
    # =====================================

    def attention(
        self,
        x,
        layer,
        idx,
        cos,
        sin,
    ):

        B, L, _ = x.shape

        attn = layer.self_attn

        start = self.position
        end = start + L

        if B != 1:

            raise ValueError(
                "Current implementation supports batch size 1"
            )

        if end > self.max_seq_len:

            raise ValueError(
                f"KV Cache overflow: {end} > "
                f"{self.max_seq_len}"
            )

        # ---------------------------------
        # QKV Projection
        # ---------------------------------

        q = attn.q_proj(x).view(
            B,
            L,
            self.h,
            self.d,
        ).transpose(1, 2)

        k = attn.k_proj(x).view(
            B,
            L,
            self.kv_h,
            self.d,
        ).transpose(1, 2)

        v = attn.v_proj(x).view(
            B,
            L,
            self.kv_h,
            self.d,
        ).transpose(1, 2)

        # ---------------------------------
        # RoPE
        # ---------------------------------

        q, k = self.rope(
            q,
            k,
            cos,
            sin,
        )

        # ---------------------------------
        # Dynamic KV Cache
        # ---------------------------------

        if self.cache_mode == "dynamic":

            if self.cache[idx] is None:

                self.cache[idx] = (k, v)

            else:

                old_k, old_v = self.cache[idx]

                k = torch.cat(
                    (old_k, k),
                    dim=2,
                )

                v = torch.cat(
                    (old_v, v),
                    dim=2,
                )

                self.cache[idx] = (k, v)

        # ---------------------------------
        # Preallocated KV Cache
        # ---------------------------------

        else:

            self.k_cache[idx][
                :, :, start:end, :
            ].copy_(k)

            self.v_cache[idx][
                :, :, start:end, :
            ].copy_(v)

            k = self.k_cache[idx][
                :, :, :end, :
            ]

            v = self.v_cache[idx][
                :, :, :end, :
            ]

        # ---------------------------------
        # GQA
        # ---------------------------------

        k = k.repeat_interleave(
            self.groups,
            dim=1,
        )

        v = v.repeat_interleave(
            self.groups,
            dim=1,
        )

        # ---------------------------------
        # Attention Scores
        # ---------------------------------

        scores = (
            q @ k.transpose(-1, -2)
        ) * (self.d ** -0.5)

        # ---------------------------------
        # Causal Mask
        # ---------------------------------

        q_pos = torch.arange(
            start,
            end,
            device=x.device,
        )

        k_pos = torch.arange(
            end,
            device=x.device,
        )

        mask = (
            k_pos[None, :]
            > q_pos[:, None]
        )

        scores = scores.masked_fill(
            mask,
            float("-inf"),
        )

        # ---------------------------------
        # Softmax
        # ---------------------------------

        if self.backend == "cuda":

            probs = self.ops.softmax(
                scores.float().contiguous()
            ).to(q.dtype)

        else:

            probs = torch.softmax(
                scores,
                dim=-1,
                dtype=torch.float32,
            ).to(q.dtype)

        # ---------------------------------
        # Attention Output
        # ---------------------------------

        out = probs @ v

        out = out.transpose(
            1, 2
        ).reshape(
            B,
            L,
            self.h * self.d,
        )

        return attn.o_proj(out)

    # =====================================
    # 13. SwiGLU MLP
    # =====================================

    def mlp(self, x, layer):

        mlp = layer.mlp

        gate = F.silu(
            mlp.gate_proj(x)
        )

        up = mlp.up_proj(x)

        return mlp.down_proj(
            gate * up
        )

    # =====================================
    # 14. Transformer Forward
    # =====================================

    @torch.inference_mode()
    def forward(self, input_ids):

        if input_ids.ndim != 2:

            raise ValueError(
                "input_ids must have shape [B, L]"
            )

        B, L = input_ids.shape

        if B != 1:

            raise ValueError(
                "Current implementation supports batch size 1"
            )

        if self.position + L > self.max_seq_len:

            raise ValueError(
                "Maximum sequence length exceeded"
            )

        # ---------------------------------
        # Embedding
        # ---------------------------------

        x = self.model.model.embed_tokens(
            input_ids
        )

        # ---------------------------------
        # RoPE Position Embedding
        # ---------------------------------

        pos = torch.arange(
            self.position,
            self.position + L,
            device=x.device,
            dtype=torch.float32,
        )

        freq = torch.outer(
            pos,
            self.inv_freq,
        )

        emb = torch.cat(
            (freq, freq),
            dim=-1,
        )

        cos = emb.cos()[
            None, None
        ].to(x.dtype)

        sin = emb.sin()[
            None, None
        ].to(x.dtype)

        # ---------------------------------
        # Transformer Layers
        # ---------------------------------

        for idx, layer in enumerate(
            self.model.model.layers
        ):

            residual = x

            x = self.rmsnorm(
                x,
                layer.input_layernorm.weight,
            )

            x = residual + self.attention(
                x,
                layer,
                idx,
                cos,
                sin,
            )

            residual = x

            x = self.rmsnorm(
                x,
                layer.post_attention_layernorm.weight,
            )

            x = residual + self.mlp(
                x,
                layer,
            )

        # ---------------------------------
        # Final RMSNorm
        # ---------------------------------

        x = self.rmsnorm(
            x,
            self.model.model.norm.weight,
        )

        # Update position after all layers
        self.position += L

        return self.model.lm_head(
            x[:, -1:, :]
        )

    # =====================================
    # 15. Encode
    # =====================================

    def encode(self, prompt):

        text = self.tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

        return self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(self.device)

    # =====================================
    # 16. Generate
    # =====================================

    @torch.inference_mode()
    def generate(
        self,
        prompt,
        max_new_tokens=64,
    ):

        if max_new_tokens <= 0:

            raise ValueError(
                "max_new_tokens must be positive"
            )

        self.reset_cache()

        ids = self.encode(prompt)

        if (
            ids.shape[1] + max_new_tokens - 1
            > self.max_seq_len
        ):

            raise ValueError(
                "Prompt + generation exceeds KV Cache capacity"
            )

        generated = []

        eos = self.model.generation_config.eos_token_id

        if eos is None:
            stop_ids = set()

        elif isinstance(eos, int):
            stop_ids = {eos}

        else:
            stop_ids = set(eos)

        torch.cuda.synchronize()

        start = time.perf_counter()

        # Prefill
        logits = self.forward(ids)

        next_id = logits[:, -1].argmax(
            dim=-1,
            keepdim=True,
        )

        torch.cuda.synchronize()

        ttft = time.perf_counter() - start

        # Decode
        decode_start = time.perf_counter()

        for i in range(max_new_tokens):

            token = next_id.item()

            generated.append(token)

            if token in stop_ids:
                break

            if i + 1 < max_new_tokens:

                logits = self.forward(next_id)

                next_id = logits[:, -1].argmax(
                    dim=-1,
                    keepdim=True,
                )

        torch.cuda.synchronize()

        end = time.perf_counter()

        decode_elapsed = end - decode_start

        total_elapsed = end - start

        text = self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )

        count = len(generated)

        print("\n========== Mini-InferenceLab ==========")

        print("Backend:", self.backend)

        print("Cache mode:", self.cache_mode)

        print("Prompt tokens:", ids.shape[1])

        print("Generated tokens:", count)

        print(
            f"TTFT: {ttft * 1000:.2f} ms"
        )

        if count > 1:

            tpot = (
                decode_elapsed * 1000
                / (count - 1)
            )

            print(f"TPOT: {tpot:.2f} ms")

        else:

            print("TPOT: N/A")

        print(
            f"Throughput: "
            f"{count / total_elapsed:.2f} tok/s"
        )

        print(
            f"KV Cache Memory: "
            f"{self.get_cache_memory_mb():.2f} MiB"
        )

        print(
            f"Peak allocated VRAM: "
            f"{torch.cuda.max_memory_allocated() / 1024**2:.2f} MiB"
        )

        return text


# =========================================
# 17. Main
# =========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct",
    )

    parser.add_argument(
        "--backend",
        choices=["torch", "cuda"],
        default="torch",
    )

    parser.add_argument(
        "--cache-mode",
        choices=["dynamic", "preallocated"],
        default="preallocated",
    )

    parser.add_argument(
        "--prompt",
        default="请简单解释什么是GPU并行计算。",
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
    )

    args = parser.parse_args()

    engine = MiniQwen(
        model_path=args.model,
        backend=args.backend,
        max_seq_len=args.max_seq_len,
    )

    engine.set_cache_mode(
        args.cache_mode
    )

    torch.cuda.reset_peak_memory_stats()

    result = engine.generate(
        args.prompt,
        args.max_tokens,
    )

    print("\nGenerated text:")
    print(result)


if __name__ == "__main__":
    main()
