import argparse
import time

import torch
import torch.nn.functional as F

from miniinfer.kernels.paged_attention import (
    load_extension,
    prepare_decode,
    paged_decode,
)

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
        cache_mode="preallocated",
        block_size=16,
    ):

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")

        if backend not in ("torch", "cuda"):
            raise ValueError("Invalid backend")

        if max_seq_len <= 0 or block_size <= 0:
            raise ValueError("Invalid cache configuration")

        self.device = "cuda"
        self.dtype = torch.float16
        self.backend = backend
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.request_id = "default_request"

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

        self.h = self.config.num_attention_heads
        self.kv_h = self.config.num_key_value_heads

        self.d = (
            getattr(self.config, "head_dim", None)
            or self.config.hidden_size // self.h
        )

        if self.h % self.kv_h != 0:
            raise ValueError("Invalid GQA configuration")

        self.groups = self.h // self.kv_h
        self.eps = self.config.rms_norm_eps

        self.num_layers = len(
            self.model.model.layers
        )

        # =====================================
        # 2. CUDA Operators
        # =====================================

        self.ops = None

        if backend == "cuda":
            import miniinfer_cuda
            self.ops = miniinfer_cuda

        # =====================================
        # 3. RoPE
        # =====================================

        theta = self.config.rope_theta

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
        # 4. Cache Initialization
        # =====================================

        self.cache_mode = None

        self.cache = None
        self.k_cache = None
        self.v_cache = None
        self.pool = None

        self.position = 0

        self.set_cache_mode(cache_mode)

    # =====================================
    # 5. Preallocated Cache
    # =====================================

    def _allocate_preallocated_cache(self):

        shape = (
            1,
            self.kv_h,
            self.max_seq_len,
            self.d,
        )

        self.k_cache = [
            torch.empty(
                shape,
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(self.num_layers)
        ]

        self.v_cache = [
            torch.empty(
                shape,
                device=self.device,
                dtype=self.dtype,
            )
            for _ in range(self.num_layers)
        ]

    # =====================================
    # 6. Paged Cache
    # =====================================

    def _allocate_paged_cache(self):

        from miniinfer.runtime.kv_cache_pool import (
            KVCachePool,
        )

        num_blocks = (
            self.max_seq_len + self.block_size - 1
        ) // self.block_size

        self.pool = KVCachePool(
            num_layers=self.num_layers,
            num_blocks=num_blocks,
            block_size=self.block_size,
            num_kv_heads=self.kv_h,
            head_dim=self.d,
            dtype=self.dtype,
            device=self.device,
        )

    # =====================================
    # 7. Switch Cache Mode
    # =====================================

    def set_cache_mode(self, mode):

        valid_modes = (
            "dynamic",
            "preallocated",
            "paged",
            "paged_cuda",
        )

        if mode not in valid_modes:
            raise ValueError(
                f"Invalid cache mode: {mode}"
            )

        if mode == "paged_cuda":
            load_extension()

        if mode == self.cache_mode:
            self.reset_cache()
            return

        torch.cuda.synchronize()

        # Release old cache references

        self.cache = None
        self.k_cache = None
        self.v_cache = None
        self.pool = None

        self.cache_mode = mode

        if mode == "dynamic":

            self.cache = [
                None for _ in range(self.num_layers)
            ]

        elif mode == "preallocated":

            self._allocate_preallocated_cache()

        else:

            self._allocate_paged_cache()

        self.reset_cache()

    # =====================================
    # 8. Reset Cache
    # =====================================

    def reset_cache(self):

        if self.cache_mode == "dynamic":

            self.cache = [
                None for _ in range(self.num_layers)
            ]

        elif self.cache_mode in ("paged", "paged_cuda"):

            self.pool.free_request(
                self.request_id
            )

        # Reset logical position and decode metadata.

        self._decode_plan = None
        self.position = 0

    # =====================================
    # 9. Cache Memory Statistics
    # =====================================

    def get_cache_memory_mb(self):

        if self.cache_mode in ("paged", "paged_cuda"):

            return self.pool.memory_mib()

        tensors = []

        if self.cache_mode == "dynamic":

            for item in self.cache:

                if item is not None:
                    tensors.extend(item)

        else:

            tensors = (
                self.k_cache + self.v_cache
            )

        return sum(
            x.numel() * x.element_size()
            for x in tensors
        ) / 1024**2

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

        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin

        return q, k

    # =====================================
    # 12. Unified KV Cache Interface
    # =====================================

    def update_kv_cache(
        self,
        layer_id,
        k,
        v,
        start,
        end,
    ):

        # ---------------------------------
        # Dynamic
        # ---------------------------------

        if self.cache_mode == "dynamic":

            old = self.cache[layer_id]

            if old is not None:

                old_k, old_v = old

                k = torch.cat(
                    (old_k, k),
                    dim=2,
                )

                v = torch.cat(
                    (old_v, v),
                    dim=2,
                )

            self.cache[layer_id] = (k, v)

        # ---------------------------------
        # Preallocated
        # ---------------------------------

        elif self.cache_mode == "preallocated":

            self.k_cache[layer_id][
                :, :, start:end, :
            ].copy_(k)

            self.v_cache[layer_id][
                :, :, start:end, :
            ].copy_(v)

            k = self.k_cache[layer_id][
                :, :, :end, :
            ]

            v = self.v_cache[layer_id][
                :, :, :end, :
            ]

        # ---------------------------------
        # Paged
        # ---------------------------------

        else:

            self.pool.write(
                layer_id=layer_id,
                request_id=self.request_id,
                start=start,
                k=k,
                v=v,
            )

            k, v = self.pool.read(
                layer_id=layer_id,
                request_id=self.request_id,
                length=end,
            )

        return k, v

    # =====================================
    # 13. GQA Attention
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

        # QKV projection

        q = attn.q_proj(x).view(
            B, L, self.h, self.d
        ).transpose(1, 2)

        k = attn.k_proj(x).view(
            B, L, self.kv_h, self.d
        ).transpose(1, 2)

        v = attn.v_proj(x).view(
            B, L, self.kv_h, self.d
        ).transpose(1, 2)

        # Apply RoPE

        q, k = self.rope(q, k, cos, sin)

        # Fused PagedAttention Decode path.

        if self.cache_mode == "paged_cuda" and L == 1:

            out = paged_decode(
                pool=self.pool,
                layer_id=idx,
                request_id=self.request_id,
                position=start,
                q=q,
                k=k,
                v=v,
                plan=self._decode_plan,
            )

            out = out.transpose(
                1, 2
            ).reshape(
                B, L, self.h * self.d
            )

            return attn.o_proj(out)

        # Update cache

        k, v = self.update_kv_cache(
            layer_id=idx,
            k=k,
            v=v,
            start=start,
            end=end,
        )

        # GQA expansion

        k = k.repeat_interleave(
            self.groups,
            dim=1,
        )

        v = v.repeat_interleave(
            self.groups,
            dim=1,
        )

        # Attention scores

        scores = (
            q @ k.transpose(-1, -2)
        ) * (self.d ** -0.5)

        # Causal mask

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

        # Softmax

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

        # Attention output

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
    # 14. SwiGLU MLP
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
    # 15. Transformer Forward
    # =====================================

    @torch.inference_mode()
    def forward(self, input_ids):

        if input_ids.ndim != 2:
            raise ValueError(
                "input_ids must have shape [B, L]"
            )

        B, L = input_ids.shape

        if B != 1 or L <= 0:
            raise ValueError(
                "Expected batch size 1 and non-empty input"
            )

        end = self.position + L

        if end > self.max_seq_len:
            raise ValueError(
                "Maximum sequence length exceeded"
            )

        # Allocate physical blocks once per forward.
        # All transformer layers share the block table.

        if self.cache_mode in ("paged", "paged_cuda"):

            self.pool.reserve(
                request_id=self.request_id,
                total_tokens=end,
            )

        if self.cache_mode == "paged_cuda" and L == 1:

            self._decode_plan = prepare_decode(
                pool=self.pool,
                request_id=self.request_id,
                position=self.position,
                previous=self._decode_plan,
            )

        # Embedding

        x = self.model.model.embed_tokens(
            input_ids
        )

        # RoPE

        pos = torch.arange(
            self.position,
            end,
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

        cos = emb.cos()[None, None].to(x.dtype)
        sin = emb.sin()[None, None].to(x.dtype)

        # Transformer layers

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

        # Final RMSNorm

        x = self.rmsnorm(
            x,
            self.model.model.norm.weight,
        )

        logits = self.model.lm_head(
            x[:, -1:, :]
        )

        self.position = end

        return logits

    # =====================================
    # 16. Encode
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
    # 17. Generation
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
                "Prompt + generation exceeds cache capacity"
            )

        eos = self.model.generation_config.eos_token_id

        if eos is None:
            stop_ids = set()
        elif isinstance(eos, int):
            stop_ids = {eos}
        else:
            stop_ids = set(eos)

        generated = []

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

        count = len(generated)

        elapsed = end - start

        print("\n========== Mini-InferenceLab ==========")

        print("Backend:", self.backend)

        print("Cache mode:", self.cache_mode)

        print("Prompt tokens:", ids.shape[1])

        print("Generated tokens:", count)

        print(f"TTFT: {ttft * 1000:.2f} ms")

        if count > 1:

            tpot = (
                (end - decode_start)
                * 1000
                / (count - 1)
            )

            print(f"TPOT: {tpot:.2f} ms")

        else:

            print("TPOT: N/A")

        print(
            f"Throughput: "
            f"{count / elapsed:.2f} tok/s"
        )

        print(
            f"KV Cache Memory: "
            f"{self.get_cache_memory_mb():.2f} MiB"
        )

        print(
            f"Peak allocated VRAM: "
            f"{torch.cuda.max_memory_allocated() / 1024**2:.2f} MiB"
        )

        if self.cache_mode in ("paged", "paged_cuda"):

            print(
                "Used blocks:",
                self.pool.manager.num_used_blocks,
            )

            print(
                "Free blocks:",
                self.pool.manager.num_free_blocks,
            )

        return self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        )


# =========================================
# 18. CLI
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
        choices=[
            "dynamic",
            "preallocated",
            "paged",
            "paged_cuda",
        ],
        default="preallocated",
    )

    parser.add_argument(
        "--block-size",
        type=int,
        default=16,
    )

    parser.add_argument(
        "--max-seq-len",
        type=int,
        default=2048,
    )

    parser.add_argument(
        "--max-tokens",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--prompt",
        default="请解释什么是CUDA。",
    )

    args = parser.parse_args()

    engine = MiniQwen(
        model_path=args.model,
        backend=args.backend,
        max_seq_len=args.max_seq_len,
        cache_mode=args.cache_mode,
        block_size=args.block_size,
    )

    # Warmup

    engine.forward(
        engine.encode("你好")[:, :args.max_seq_len]
    )

    torch.cuda.synchronize()

    engine.reset_cache()

    torch.cuda.reset_peak_memory_stats()

    result = engine.generate(
        args.prompt,
        args.max_tokens,
    )

    print("\nGenerated text:")
    print(result)


if __name__ == "__main__":
    main()
