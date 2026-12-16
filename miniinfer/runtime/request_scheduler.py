import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

import torch


class RequestStatus(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"


@dataclass
class Request:

    request_id: str
    input_ids: torch.Tensor
    max_new_tokens: int

    status: RequestStatus = RequestStatus.WAITING

    generated_ids: list = field(default_factory=list)

    position: int = 0
    decode_plan: object = None

    arrival_time: float = field(
        default_factory=time.perf_counter
    )

    start_time: float = 0.0
    first_token_time: float = 0.0
    finish_time: float = 0.0

    @property
    def prompt_length(self):
        return self.input_ids.shape[1]

    @property
    def required_tokens(self):
        return (
            self.prompt_length
            + self.max_new_tokens
            - 1
        )

    @property
    def ttft_ms(self):
        return (
            self.first_token_time
            - self.arrival_time
        ) * 1000

    @property
    def tpot_ms(self):

        count = len(self.generated_ids)

        if count <= 1:
            return 0.0

        return (
            self.finish_time
            - self.first_token_time
        ) * 1000 / (count - 1)


class RequestScheduler:

    def __init__(
        self,
        engine,
        max_running_requests=4,
    ):

        if engine.cache_mode != "paged_cuda":
            raise ValueError(
                "Scheduler requires paged_cuda mode"
            )

        if max_running_requests <= 0:
            raise ValueError(
                "max_running_requests must be positive"
            )

        self.engine = engine
        self.pool = engine.pool

        self.max_running_requests = (
            max_running_requests
        )

        # Start with an empty KV cache pool.
        self.engine.reset_cache()

        if self.pool.manager.num_used_blocks != 0:
            raise RuntimeError(
                "Scheduler requires an empty cache pool"
            )

        self.waiting = deque()

        self.running = {}

        self.finished = {}

        self.requests = {}

        self.counter = 0

        self.iteration = 0

        eos = (
            engine.model.generation_config.eos_token_id
        )

        if eos is None:
            self.eos_ids = set()
        elif isinstance(eos, int):
            self.eos_ids = {eos}
        else:
            self.eos_ids = set(eos)

    # =====================================
    # 1. Submit Request
    # =====================================

    def submit(
        self,
        prompt,
        max_new_tokens=64,
    ):

        if max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be positive"
            )

        ids = self.engine.encode(prompt)

        request_id = f"request_{self.counter}"

        request = Request(
            request_id=request_id,
            input_ids=ids,
            max_new_tokens=max_new_tokens,
        )

        if (
            request.required_tokens
            > self.engine.max_seq_len
        ):
            raise ValueError(
                "Request exceeds maximum context length"
            )

        if request.required_tokens > 8192:
            raise ValueError(
                "PagedAttention V1 supports up to 8192 tokens"
            )

        self.counter += 1

        self.requests[request_id] = request

        self.waiting.append(request)

        return request_id

    # =====================================
    # 2. Request Admission
    # =====================================

    def admit_requests(self):

        while (
            self.waiting
            and len(self.running)
            < self.max_running_requests
        ):

            request = self.waiting[0]

            required_blocks = (
                request.required_tokens
                + self.pool.block_size - 1
            ) // self.pool.block_size

            if (
                required_blocks
                > self.pool.manager.num_free_blocks
            ):

                # FCFS: wait until enough blocks
                # become available.

                break

            # Reserve enough blocks for the entire
            # request to avoid decode-time deadlock.

            self.pool.reserve(
                request.request_id,
                request.required_tokens,
            )

            self.waiting.popleft()

            request.status = RequestStatus.RUNNING

            request.start_time = time.perf_counter()

            self.running[
                request.request_id
            ] = request

    # =====================================
    # 3. Restore Request Context
    # =====================================

    def activate_request(self, request):

        self.engine.request_id = request.request_id

        self.engine.position = request.position

        self.engine._decode_plan = (
            request.decode_plan
        )

    # =====================================
    # 4. Execute One Forward
    # =====================================

    @torch.inference_mode()
    def execute_request(self, request):

        self.activate_request(request)

        if request.position == 0:

            # Prefill
            ids = request.input_ids

        else:

            # Decode one token
            ids = torch.tensor(
                [[request.generated_ids[-1]]],
                dtype=torch.long,
                device=self.engine.device,
            )

        logits = self.engine.forward(ids)

        next_token = logits[
            :, -1, :
        ].argmax(dim=-1).item()

        # item() synchronizes token selection.
        now = time.perf_counter()

        request.position = self.engine.position

        request.decode_plan = (
            self.engine._decode_plan
        )

        request.generated_ids.append(next_token)

        if len(request.generated_ids) == 1:

            request.first_token_time = now

        reached_eos = (
            next_token in self.eos_ids
        )

        reached_limit = (
            len(request.generated_ids)
            >= request.max_new_tokens
        )

        if reached_eos or reached_limit:

            self.finish_request(request, now)

    # =====================================
    # 5. Finish and Release Cache
    # =====================================

    def finish_request(
        self,
        request,
        finish_time,
    ):

        request.status = RequestStatus.FINISHED

        request.finish_time = finish_time

        self.pool.free_request(
            request.request_id
        )

        request.decode_plan = None

        self.engine._decode_plan = None
        self.engine.position = 0

        self.running.pop(
            request.request_id
        )

        self.finished[
            request.request_id
        ] = request

    # =====================================
    # 6. One Scheduling Iteration
    # =====================================

    def step(self):

        self.iteration += 1

        self.admit_requests()

        # Snapshot: requests may finish and leave
        # the running dictionary during iteration.

        active = list(
            self.running.values()
        )

        if not active and self.waiting:

            raise RuntimeError(
                "Scheduler cannot make progress"
            )

        for request in active:

            self.execute_request(request)

        return len(active)

    # =====================================
    # 7. Run All Requests
    # =====================================

    def run(self):

        try:

            while self.waiting or self.running:

                self.step()

        except Exception:

            # Release resources if execution fails.

            for request in self.running.values():

                self.pool.free_request(
                    request.request_id
                )

                request.decode_plan = None

                request.status = RequestStatus.FAILED

            for request in self.waiting:

                request.status = RequestStatus.FAILED

            self.running.clear()
            self.waiting.clear()

            self.engine.position = 0
            self.engine._decode_plan = None

            raise

        return self.finished

    # =====================================
    # 8. Get Request Output
    # =====================================

    def get_output(self, request_id):

        request = self.finished[request_id]

        return self.engine.tokenizer.decode(
            request.generated_ids,
            skip_special_tokens=True,
        )

    # =====================================
    # 9. Scheduler Statistics
    # =====================================

    def print_status(self):

        print("\n========== Scheduler ==========")

        print("Iteration:", self.iteration)

        print("Waiting:", len(self.waiting))

        print("Running:", len(self.running))

        print("Finished:", len(self.finished))

        print(
            "Used blocks:",
            self.pool.manager.num_used_blocks,
        )

        print(
            "Free blocks:",
            self.pool.manager.num_free_blocks,
        )

        for request in self.running.values():

            print(
                f"  {request.request_id}: "
                f"position={request.position}, "
                f"generated={len(request.generated_ids)}, "
                f"blocks="
                f"{self.pool.get_block_table(request.request_id)}"
            )
