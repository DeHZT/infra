import time

import torch

from miniinfer.runtime.request_scheduler import (
    RequestStatus,
)

from miniinfer.runtime.continuous_scheduler import (
    ContinuousScheduler,
)

from miniinfer.runtime.prefix_cache_manager import (
    PrefixCacheManager,
)


class PrefixScheduler(ContinuousScheduler):

    def __init__(
        self,
        engine,
        max_running_requests=4,
        max_cached_blocks=128,
        namespace="qwen-fp16",
    ):

        super().__init__(
            engine,
            max_running_requests,
        )

        self.prefix_cache = PrefixCacheManager(
            pool=self.pool,
            namespace=namespace,
            max_cached_blocks=max_cached_blocks,
        )

        self.prefix_hits = 0
        self.prefix_misses = 0

        self.reused_tokens = 0
        self.total_prompt_tokens = 0

    # =====================================
    # Request Admission
    # =====================================

    def admit_requests(self):

        while (
            self.waiting
            and len(self.running)
            < self.max_running_requests
        ):

            request = self.waiting[0]

            tokens = request.input_ids[0].tolist()

            matched = self.prefix_cache.acquire(
                request_id=request.request_id,
                token_ids=tokens,
                total_tokens=request.required_tokens,
            )

            if matched is None:

                # Wait until other requests finish.

                break

            self.waiting.popleft()

            request.status = RequestStatus.RUNNING

            request.start_time = time.perf_counter()

            request.cached_prefix_tokens = matched

            # Keep position=0 until prefill executes,
            # so ContinuousScheduler classifies this
            # request as a prefill request.

            request.position = 0

            self.total_prompt_tokens += len(tokens)

            self.reused_tokens += matched

            if matched > 0:
                self.prefix_hits += 1
            else:
                self.prefix_misses += 1

            self.running[
                request.request_id
            ] = request

    # =====================================
    # Prefix-aware Prefill
    # =====================================

    @torch.inference_mode()
    def execute_request(self, request):

        if request.generated_ids:

            return super().execute_request(
                request
            )

        self.activate_request(request)

        matched = request.cached_prefix_tokens

        self.engine.position = matched

        # Only compute the uncached suffix.

        suffix = request.input_ids[
            :, matched:
        ].contiguous()

        if suffix.shape[1] == 0:
            raise RuntimeError("Empty prefill suffix")

        logits = self.engine.forward(suffix)

        token = logits[
            :, -1, :
        ].argmax(dim=-1).item()

        now = time.perf_counter()

        request.position = self.engine.position

        request.decode_plan = (
            self.engine._decode_plan
        )

        request.generated_ids.append(token)

        request.first_token_time = now

        # Publish only completely computed prompt
        # blocks, not reserved or unwritten blocks.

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

    # =====================================
    # Metrics
    # =====================================

    @property
    def hit_rate(self):

        total = (
            self.prefix_hits
            + self.prefix_misses
        )

        return (
            self.prefix_hits / total
            if total else 0.0
        )

    @property
    def token_reuse_rate(self):

        return (
            self.reused_tokens
            / self.total_prompt_tokens
            if self.total_prompt_tokens else 0.0
        )

    def print_prefix_stats(self):

        print("\n========== Prefix Caching ==========")

        print("Prefix hits:", self.prefix_hits)

        print("Prefix misses:", self.prefix_misses)

        print(
            f"Hit rate: {self.hit_rate * 100:.2f}%"
        )

        print(
            "Total prompt tokens:",
            self.total_prompt_tokens,
        )

        print(
            "Reused prompt tokens:",
            self.reused_tokens,
        )

        print(
            f"Token reuse rate: "
            f"{self.token_reuse_rate * 100:.2f}%"
        )

        self.prefix_cache.print_status()

    def clear_prefix_cache(self):

        if self.running or self.waiting:
            raise RuntimeError(
                "Cannot clear cache during scheduling"
            )

        self.prefix_cache.clear()
