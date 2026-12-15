import argparse
import time

import torch
import torch.nn.functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer

import miniinfer_cuda as ops


class MiniQwen:

    def __init__(
        self,
        model_path="Qwen/Qwen2.5-0.5B-Instruct",
        backend="torch",
    ):
        self.device = "cuda"
        self.dtype = torch.float16
        self.backend = backend

        # 只借助 Hugging Face 加载模型权重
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
        self.d = self.config.hidden_size // self.h
        self.groups = self.h // self.kv_h

        self.eps = self.config.rms_norm_eps

        self.inv_freq = 1.0 / (
            self.config.rope_theta **
            (
                torch.arange(
                    0, self.d, 2,
                    device=self.device,
                    dtype=torch.float32,
                ) / self.d
            )
        )

        self.reset_cache()

    def reset_cache(self):
        self.cache = [
            None for _ in self.model.model.layers
        ]
        self.position = 0

    # ================= RMSNorm =================

    def rmsnorm(self, x, weight):

        if self.backend == "cuda":
            return ops.rmsnorm(
                x.float().contiguous(),
                weight.float().contiguous(),
                self.eps,
            ).to(x.dtype)

        z = x.float()
        z = z * torch.rsqrt(
            z.square().mean(-1, keepdim=True)
            + self.eps
        )
        return z.to(x.dtype) * weight

    # ================= RoPE =================

    def rotate_half(self, x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((-b, a), dim=-1)

    def rope(self, q, k, cos, sin):
        q = q * cos + self.rotate_half(q) * sin
        k = k * cos + self.rotate_half(k) * sin
        return q, k

    # ================= GQA Attention =================

    def attention(self, x, layer, idx, cos, sin):

        B, L, _ = x.shape
        attn = layer.self_attn

        q = attn.q_proj(x).view(
            B, L, self.h, self.d
        ).transpose(1, 2)

        k = attn.k_proj(x).view(
            B, L, self.kv_h, self.d
        ).transpose(1, 2)

        v = attn.v_proj(x).view(
            B, L, self.kv_h, self.d
        ).transpose(1, 2)

        q, k = self.rope(q, k, cos, sin)

        # 基础连续 KV Cache
        if self.cache[idx] is not None:
            old_k, old_v = self.cache[idx]

            k = torch.cat((old_k, k), dim=2)
            v = torch.cat((old_v, v), dim=2)

        self.cache[idx] = (k, v)

        # GQA: 每个 KV Head 对应多个 Query Heads
        k = k.repeat_interleave(
            self.groups, dim=1
        )
        v = v.repeat_interleave(
            self.groups, dim=1
        )

        scores = (
            q @ k.transpose(-1, -2)
        ) * self.d ** -0.5

        # Causal Mask：支持 Prefill 和 Decode
        q_pos = torch.arange(
            self.position,
            self.position + L,
            device=x.device,
        )
        k_pos = torch.arange(
            k.size(2),
            device=x.device,
        )

        mask = k_pos[None, :] > q_pos[:, None]

        scores = scores.masked_fill(
            mask, float("-inf")
        )

        if self.backend == "cuda":
            probs = ops.softmax(
                scores.float().contiguous()
            ).to(q.dtype)
        else:
            probs = torch.softmax(
                scores, dim=-1,
                dtype=torch.float32,
            ).to(q.dtype)

        out = probs @ v

        out = out.transpose(1, 2).reshape(
            B, L, self.h * self.d
        )

        return attn.o_proj(out)

    # ================= SwiGLU =================

    def mlp(self, x, layer):
        mlp = layer.mlp

        gate = F.silu(mlp.gate_proj(x))
        up = mlp.up_proj(x)

        return mlp.down_proj(gate * up)

    # ================= Transformer Forward =================

    @torch.inference_mode()
    def forward(self, input_ids):

        x = self.model.model.embed_tokens(input_ids)

        length = input_ids.size(1)

        pos = torch.arange(
            self.position,
            self.position + length,
            device=x.device,
            dtype=torch.float32,
        )

        freq = torch.outer(pos, self.inv_freq)
        emb = torch.cat((freq, freq), dim=-1)

        cos = emb.cos()[None, None].to(x.dtype)
        sin = emb.sin()[None, None].to(x.dtype)

        for idx, layer in enumerate(
            self.model.model.layers
        ):
            # Attention + Residual
            residual = x

            x = self.rmsnorm(
                x, layer.input_layernorm.weight
            )

            x = residual + self.attention(
                x, layer, idx, cos, sin
            )

            # FFN + Residual
            residual = x

            x = self.rmsnorm(
                x,
                layer.post_attention_layernorm.weight
            )

            x = residual + self.mlp(x, layer)

        x = self.rmsnorm(
            x, self.model.model.norm.weight
        )

        self.position += length

        # 生成时仅计算最后一个位置的 logits
        return self.model.lm_head(
            x[:, -1:, :]
        )

    def encode(self, prompt):
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        return self.tokenizer(
            text,
            return_tensors="pt",
            add_special_tokens=False,
        ).input_ids.to(self.device)

    # ================= Text Generation =================

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens=64):

        self.reset_cache()

        ids = self.encode(prompt)
        generated = []

        eos = self.model.generation_config.eos_token_id
        stop_ids = set(
            eos if isinstance(eos, list) else [eos]
        )

        torch.cuda.synchronize()
        start = time.perf_counter()

        # Prefill
        logits = self.forward(ids)
        next_id = logits[:, -1].argmax(
            dim=-1, keepdim=True
        )

        first_token = next_id.item()
        ttft = time.perf_counter() - start

        # Decode
        for i in range(max_new_tokens):

            token = next_id.item()
            generated.append(token)

            if token in stop_ids:
                break

            if i + 1 < max_new_tokens:
                logits = self.forward(next_id)
                next_id = logits[:, -1].argmax(
                    dim=-1, keepdim=True
                )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        text = self.tokenizer.decode(
            generated, skip_special_tokens=True
        )

        count = len(generated)

        print("\nBackend:", self.backend)
        print("Prompt tokens:", ids.numel())
        print("Generated tokens:", count)
        print(f"TTFT: {ttft * 1000:.2f} ms")

        if count > 1:
            print(
                f"TPOT: "
                f"{(elapsed - ttft) * 1000 / (count - 1):.2f} ms"
            )

        print(f"Throughput: {count / elapsed:.2f} tok/s")

        print(
            f"Peak allocated VRAM: "
            f"{torch.cuda.max_memory_allocated() / 1024**2:.2f} MiB"
        )

        return text


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        default="Qwen/Qwen2.5-0.5B-Instruct"
    )

    parser.add_argument(
        "--backend",
        choices=["torch", "cuda"],
        default="torch",
    )

    parser.add_argument(
        "--prompt",
        default="请简单解释什么是GPU并行计算。"
    )

    parser.add_argument(
        "--max-tokens", type=int, default=64
    )

    args = parser.parse_args()

    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")

    engine = MiniQwen(args.model, args.backend)

    # 简单预热
    engine.forward(engine.encode("你好"))
    torch.cuda.synchronize()
    engine.reset_cache()
    torch.cuda.reset_peak_memory_stats()

    result = engine.generate(
        args.prompt, args.max_tokens
    )

    print("\n生成结果：")
    print(result)


if __name__ == "__main__":
    main()
