import time
from collections import defaultdict

import torch

from miniinfer.runtime.prefix_scheduler import (
    PrefixScheduler,
)


class ChunkedScheduler(PrefixScheduler):

    def __init__(
        self,
        engine,
        max_running_requests=4,
        max_cached_blocks=128,
        chunk_size=256,
        token_budget=256,
        namespace="qwen-fp16",
    ):

        if chunk_size <= 0:
            raise ValueError("Invalid chunk size")

        if token_budget < max_running_requests:
            raise ValueError(
                "Token budget must cover running requests"
            )

        super().__init__(
            engine=engine,
            max_running_requests=max_running_requests,
            max_cached_blocks=max_cached_blocks,
            namespace=namespace,
        )

        self.chunk_size = chunk_size
        self.token_budget = token_budget

        # Request ID -> prefill chunk sizes
        self.prefill_history = defaultdict(list)

        # Request ID -> output token timestamps
        self.token_times = defaultdict(list)

        # Per-iteration token budget statistics
        self.round_history = []

    # =====================================
    # 1. Execute One Prefill Chunk
    # =====================================

    @torch.inference_mode()
    def execute_prefill_chunk(
        self,
        request,
        budget,
    ):

        if request.generated_ids:
            raise RuntimeError(
                "Request has already finished prefill"
            )

        # Restore cached prefix on the first chunk.
        if request.position == 0:

            request.position = (
                request.cached_prefix_tokens
            )

        start = request.position

        remaining = (
            request.prompt_length - start
        )

        if remaining <= 0:
            raise RuntimeError("Empty prefill suffix")

        size = min(
            remaining,
            self.chunk_size,
            budget,
        )

        if size <= 0:
            return 0

        end = start + size

        self.activate_request(request)

        chunk = request.input_ids[
            :, start:end
        ].contiguous()

        logits = self.engine.forward(chunk)

        request.position = self.engine.position

        request.decode_plan = (
            self.engine._decode_plan
        )

        assert request.position == end

        self.prefill_history[
            request.request_id
        ].append(size)

        # Intermediate chunks only update KV cache.
        # Do not sample output tokens yet.

        if end < request.prompt_length:
            return size

        # =====================================
        # 2. Complete Prefill
        # =====================================

        token = logits[
            :, -1, :
        ].argmax(dim=-1).item()

        now = time.perf_counter()

        request.generated_ids.append(token)

        request.first_token_time = now

        self.token_times[
            request.request_id
        ].append(now)

        # Publish only fully computed prompt blocks.

        self.prefix_cache.publish(
            request.request_id,
            request.input_ids[0].tolist(),
        )

        if (
            token in self.eos_ids
            or len(request.generated_ids)
            >= request.max_new_tokens
        ):

            self.finish_request(
                request,
                now,
            )

        return size

    # =====================================
    # 3. Batched Decode
    # =====================================

    @torch.inference_mode()
    def execute_decode_batch(
        self,
        requests,
    ):

        if not requests:
            return

        batch_size = len(requests)

        logits = self.runner.decode(
            requests
        )

        tokens = logits[
            :, -1, :
        ].argmax(dim=-1).tolist()

        now = time.perf_counter()

        self.decode_batches += 1
        self.decode_tokens += batch_size

        self.max_batch_size = max(
            self.max_batch_size,
            batch_size,
        )

        self.batch_history.append(
            batch_size
        )

        for request, token in zip(
            requests,
            tokens,
        ):

            request.generated_ids.append(token)

            self.token_times[
                request.request_id
            ].append(now)

            if (
                token in self.eos_ids
                or len(request.generated_ids)
                >= request.max_new_tokens
            ):

                self.finish_request(
                    request,
                    now,
                )

    # =====================================
    # 4. Token Budget Scheduling
    # =====================================

    def step(self):

        self.iteration += 1

        self.admit_requests()

        active = list(
            self.running.values()
        )

        if not active and self.waiting:
            raise RuntimeError(
                "Scheduler cannot make progress"
            )

        decode_requests = [
            r for r in active
            if r.generated_ids
        ]

        prefill_requests = [
            r for r in active
            if not r.generated_ids
        ]

        budget = self.token_budget

        # Decode first.
        # Each decode request consumes one token.

        self.execute_decode_batch(
            decode_requests
        )

        decode_count = len(
            decode_requests
        )

        budget -= decode_count

        prefill_count = 0

        # FCFS prefill, at most one chunk
        # per request in each iteration.

        for request in prefill_requests:

            if budget <= 0:
                break

            used = self.execute_prefill_chunk(
                request,
                budget,
            )

            budget -= used
            prefill_count += used

        total = (
            decode_count + prefill_count
        )

        assert total <= self.token_budget

        self.round_history.append({
            "iteration": self.iteration,
            "decode": decode_count,
            "prefill": prefill_count,
            "total": total,
        })

        return len(active)

    # =====================================
    # 5. Inter-token Latency
    # =====================================

    def get_itls(self, request_id):

        times = self.token_times[
            request_id
        ]

        return [
            (b - a) * 1000
            for a, b in zip(
                times,
                times[1:],
            )
        ]

    # =====================================
    # 6. Statistics
    # =====================================

    def print_chunk_stats(self):

        print(
            "\n========== Chunked Prefill =========="
        )

        print("Chunk size:", self.chunk_size)

        print("Token budget:", self.token_budget)

        print(
            "Total iterations:",
            self.iteration,
        )

        total_chunks = sum(
            len(chunks)
            for chunks
            in self.prefill_history.values()
        )

        print("Prefill chunks:", total_chunks)

        max_round_tokens = max(
            (
                row["total"]
                for row in self.round_history
            ),
            default=0,
        )

        print(
            "Maximum tokens per iteration:",
            max_round_tokens,
        )

        for request_id, chunks in (
            self.prefill_history.items()
        ):

            print(
                f"{request_id}: "
                f"chunks={chunks}, "
                f"computed={sum(chunks)}"
            )

            itls = self.get_itls(
                request_id
            )

            if itls:

                print(
                    f"  Mean ITL="
                    f"{sum(itls) / len(itls):.2f} ms, "
                    f"Max ITL={max(itls):.2f} ms"
                )
