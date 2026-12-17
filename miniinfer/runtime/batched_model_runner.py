import torch

from miniinfer.kernels.batched_paged_attention import (
    batched_paged_attention,
    load_extension,
)


class BatchedModelRunner:

    def __init__(self, engine):

        if engine.cache_mode != "paged_cuda":
            raise ValueError(
                "Batched runner requires paged_cuda"
            )

        if engine.d != 64:
            raise ValueError(
                "Current kernel requires head_dim=64"
            )

        if engine.dtype != torch.float16:
            raise ValueError("FP16 cache required")

        self.engine = engine
        self.pool = engine.pool

        # Compile outside benchmark timing.
        load_extension()

    # =====================================
    # 1. Prepare Batch Metadata
    # =====================================

    def prepare_batch(self, requests):

        engine = self.engine
        pool = self.pool

        if not requests:
            raise ValueError("Empty batch")

        request_ids = [
            r.request_id for r in requests
        ]

        if len(set(request_ids)) != len(request_ids):
            raise ValueError("Duplicate request IDs")

        positions = []
        physical_blocks = []
        offsets = []
        tables = []
        tokens = []

        for request in requests:

            position = request.position
            length = position + 1

            if position <= 0 or not request.generated_ids:
                raise ValueError(
                    "Request must complete prefill first"
                )

            if length > min(
                engine.max_seq_len, 8192
            ):
                raise ValueError(
                    "Context length exceeded"
                )

            if request.request_id not in pool.valid_lengths:
                raise ValueError("Unknown request")

            valid = pool.valid_lengths[
                request.request_id
            ]

            if any(p != position for p in valid):
                raise ValueError(
                    "Inconsistent layer cache positions"
                )

            table = pool.reserve(
                request.request_id,
                length,
            )

            logical = position // pool.block_size

            # Only include blocks needed by valid tokens.
            table = table[:logical + 1]

            if any(
                b < 0 or b >= pool.num_blocks
                for b in table
            ):
                raise ValueError("Invalid physical block")

            positions.append(position)

            physical_blocks.append(
                table[logical]
            )

            offsets.append(
                position % pool.block_size
            )

            tables.append(table)

            tokens.append(
                request.generated_ids[-1]
            )

        max_blocks = max(
            len(table) for table in tables
        )

        padded_tables = [
            table + [-1] * (
                max_blocks - len(table)
            )
            for table in tables
        ]

        device = pool.device

        return {
            "ids": torch.tensor(
                tokens,
                dtype=torch.long,
                device=device,
            ).unsqueeze(1),

            "positions": torch.tensor(
                positions,
                dtype=torch.float32,
                device=device,
            ),

            "physical_blocks": torch.tensor(
                physical_blocks,
                dtype=torch.long,
                device=device,
            ),

            "offsets": torch.tensor(
                offsets,
                dtype=torch.long,
                device=device,
            ),

            "tables": torch.tensor(
                padded_tables,
                dtype=torch.int32,
                device=device,
            ),

            "lengths": torch.tensor(
                [p + 1 for p in positions],
                dtype=torch.int32,
                device=device,
            ),

            "max_length": max(positions) + 1,
        }

    # =====================================
    # 2. Batched Attention
    # =====================================

    def attention(
        self,
        x,
        layer,
        layer_id,
        cos,
        sin,
        batch,
    ):

        engine = self.engine
        pool = self.pool

        B = x.shape[0]

        attn = layer.self_attn

        q = attn.q_proj(x).view(
            B, 1, engine.h, engine.d
        ).transpose(1, 2)

        k = attn.k_proj(x).view(
            B, 1, engine.kv_h, engine.d
        ).transpose(1, 2)

        v = attn.v_proj(x).view(
            B, 1, engine.kv_h, engine.d
        ).transpose(1, 2)

        # Each request has its own RoPE position.

        q, k = engine.rope(
            q, k, cos, sin
        )

        physical = batch["physical_blocks"]
        offsets = batch["offsets"]

        # Write new KV tokens for the whole batch.

        pool.k_cache[
            layer_id, physical, offsets
        ] = k[:, :, 0, :]

        pool.v_cache[
            layer_id, physical, offsets
        ] = v[:, :, 0, :]

        # Native GQA + direct paged cache access.

        out = batched_paged_attention(
            q,
            pool.k_cache[layer_id],
            pool.v_cache[layer_id],
            batch["tables"],
            batch["lengths"],
            batch["max_length"],
        )

        out = out.transpose(1, 2).reshape(
            B, 1, engine.h * engine.d
        )

        return attn.o_proj(out)

    # =====================================
    # 3. Batched Decode Forward
    # =====================================

    @torch.inference_mode()
    def decode(self, requests):

        engine = self.engine

        batch = self.prepare_batch(
            requests
        )

        x = engine.model.model.embed_tokens(
            batch["ids"]
        )

        # Independent positions:
        # [B] -> [B, head_dim / 2]

        freq = torch.outer(
            batch["positions"],
            engine.inv_freq,
        )

        emb = torch.cat(
            [freq, freq],
            dim=-1,
        )

        # [B, 1, 1, head_dim]

        cos = emb.cos()[
            :, None, None, :
        ].to(x.dtype)

        sin = emb.sin()[
            :, None, None, :
        ].to(x.dtype)

        for layer_id, layer in enumerate(
            engine.model.model.layers
        ):

            residual = x

            x = engine.rmsnorm(
                x,
                layer.input_layernorm.weight,
            )

            x = residual + self.attention(
                x=x,
                layer=layer,
                layer_id=layer_id,
                cos=cos,
                sin=sin,
                batch=batch,
            )

            residual = x

            x = engine.rmsnorm(
                x,
                layer.post_attention_layernorm.weight,
            )

            x = residual + engine.mlp(
                x, layer
            )

        x = engine.rmsnorm(
            x,
            engine.model.model.norm.weight,
        )

        logits = engine.model.lm_head(x)

        # Commit cache positions after all layers finish.

        for request in requests:

            new_position = request.position + 1

            self.pool.valid_lengths[
                request.request_id
            ] = [
                new_position
                for _ in range(engine.num_layers)
            ]

            request.position = new_position

            # Discard single-request decode metadata.
            request.decode_plan = None

        return logits
