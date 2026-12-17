import time

import torch

from miniinfer.runtime.request_scheduler import (
    RequestScheduler,
)

from miniinfer.runtime.batched_model_runner import (
    BatchedModelRunner,
)


class ContinuousScheduler(RequestScheduler):

    def __init__(
        self,
        engine,
        max_running_requests=4,
    ):

        super().__init__(
            engine=engine,
            max_running_requests=max_running_requests,
        )

        self.runner = BatchedModelRunner(
            engine
        )

        self.decode_batches = 0

        self.decode_tokens = 0

        self.max_batch_size = 0

        self.batch_history = []

    # =====================================
    # 1. Execute Batched Decode
    # =====================================

    @torch.inference_mode()
    def execute_decode_batch(
        self,
        requests,
    ):

        if not requests:
            return

        B = len(requests)

        logits = self.runner.decode(
            requests
        )

        # One GPU-to-CPU synchronization
        # for the entire decode batch.

        next_tokens = logits[
            :, -1, :
        ].argmax(
            dim=-1
        ).tolist()

        now = time.perf_counter()

        self.decode_batches += 1

        self.decode_tokens += B

        self.max_batch_size = max(
            self.max_batch_size,
            B,
        )

        self.batch_history.append(B)

        for request, token in zip(
            requests,
            next_tokens,
        ):

            request.generated_ids.append(token)

            reached_eos = (
                token in self.eos_ids
            )

            reached_limit = (
                len(request.generated_ids)
                >= request.max_new_tokens
            )

            if reached_eos or reached_limit:

                self.finish_request(
                    request,
                    now,
                )

    # =====================================
    # 2. One Scheduling Iteration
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

        prefill_requests = []

        decode_requests = []

        for request in active:

            if request.position == 0:

                prefill_requests.append(
                    request
                )

            else:

                decode_requests.append(
                    request
                )

        # Prioritize ongoing decode requests.

        self.execute_decode_batch(
            decode_requests
        )

        # Prefill is still executed separately.

        for request in prefill_requests:

            self.execute_request(
                request
            )

        return len(active)

    # =====================================
    # 3. Batch Statistics
    # =====================================

    def print_batch_stats(self):

        mean_batch = (
            self.decode_tokens
            / max(self.decode_batches, 1)
        )

        print("\n========== Continuous Batching ==========")

        print(
            "Decode batches:",
            self.decode_batches,
        )

        print(
            "Decode tokens:",
            self.decode_tokens,
        )

        print(
            "Maximum batch size:",
            self.max_batch_size,
        )

        print(
            f"Mean batch size: {mean_batch:.2f}"
        )

        print(
            "Batch history:",
            self.batch_history,
        )
