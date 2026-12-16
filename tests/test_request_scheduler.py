import time

import torch

from miniinfer.runtime.model_runner.qwen2 import MiniQwen

from miniinfer.runtime.request_scheduler import (
    RequestScheduler,
    RequestStatus,
)


@torch.inference_mode()
def serial_generate(engine, prompt, steps):

    engine.reset_cache()

    ids = engine.encode(prompt)

    generated = []

    for _ in range(steps):

        logits = engine.forward(ids)

        ids = logits[:, -1].argmax(
            dim=-1,
            keepdim=True,
        )

        generated.append(ids.item())

    engine.reset_cache()

    return generated


@torch.inference_mode()
def main():

    engine = MiniQwen(
        backend="cuda",
        cache_mode="paged_cuda",
        max_seq_len=2048,
        block_size=16,
    )

    prompts = [
        ("请解释什么是CUDA。", 8),
        ("请介绍什么是KV Cache。", 16),
        ("请解释Transformer的工作原理。", 12),
    ]

    # =====================================
    # 1. Warmup
    # =====================================

    serial_generate(engine, "你好", 4)

    torch.cuda.synchronize()

    # =====================================
    # 2. Serial Reference
    # =====================================

    references = []

    start = time.perf_counter()

    for prompt, steps in prompts:

        tokens = serial_generate(
            engine,
            prompt,
            steps,
        )

        references.append(tokens)

    torch.cuda.synchronize()

    serial_elapsed = time.perf_counter() - start

    # =====================================
    # 3. Initialize Scheduler
    # =====================================

    scheduler = RequestScheduler(
        engine=engine,
        max_running_requests=2,
    )

    # Disable EOS for this fixed-length test.
    scheduler.eos_ids = set()

    # Submit first two requests.

    request_ids = [
        scheduler.submit(prompt, steps)
        for prompt, steps in prompts[:2]
    ]

    torch.cuda.synchronize()

    start = time.perf_counter()

    scheduler.step()

    assert len(scheduler.running) == 2

    # Verify physical block isolation.

    table_a = set(
        scheduler.pool.get_block_table(
            request_ids[0]
        )
    )

    table_b = set(
        scheduler.pool.get_block_table(
            request_ids[1]
        )
    )

    assert table_a.isdisjoint(table_b)

    print("Multi-request block isolation: PASS")

    scheduler.print_status()

    # =====================================
    # 4. Submit New Request During Inference
    # =====================================

    prompt, steps = prompts[2]

    request_c = scheduler.submit(
        prompt,
        steps,
    )

    request_ids.append(request_c)

    assert len(scheduler.waiting) == 1

    print("Dynamic request arrival: PASS")

    # =====================================
    # 5. Run Remaining Requests
    # =====================================

    scheduler.run()

    torch.cuda.synchronize()

    scheduled_elapsed = (
        time.perf_counter() - start
    )

    # =====================================
    # 6. Verify Correctness
    # =====================================

    for i, request_id in enumerate(request_ids):

        request = scheduler.finished[
            request_id
        ]

        assert request.status == (
            RequestStatus.FINISHED
        )

        assert request.generated_ids == references[i]

        print(
            f"{request_id} matches serial output: PASS"
        )

        print(
            f"TTFT: {request.ttft_ms:.2f} ms"
        )

        print(
            f"TPOT: {request.tpot_ms:.2f} ms"
        )

        print(
            "Output:",
            scheduler.get_output(request_id),
        )

    # The third request should enter after
    # the first request finishes, but before
    # the second request finishes.

    a = scheduler.finished[request_ids[0]]
    b = scheduler.finished[request_ids[1]]
    c = scheduler.finished[request_ids[2]]

    assert c.start_time >= a.finish_time
    assert c.start_time < b.finish_time

    print("\nDynamic request admission: PASS")

    assert len(scheduler.waiting) == 0
    assert len(scheduler.running) == 0
    assert len(scheduler.finished) == 3

    assert (
        scheduler.pool.manager.num_free_blocks
        == scheduler.pool.num_blocks
    )

    print("All KV blocks reclaimed: PASS")

    # =====================================
    # 7. Performance Statistics
    # =====================================

    total_tokens = sum(
        len(r.generated_ids)
        for r in scheduler.finished.values()
    )

    print("\n========== Performance ==========")

    print("Total requests: 3")

    print("Total generated tokens:", total_tokens)

    print(
        f"Serial throughput: "
        f"{total_tokens / serial_elapsed:.2f} tok/s"
    )

    print(
        f"Scheduled throughput: "
        f"{total_tokens / scheduled_elapsed:.2f} tok/s"
    )

    scheduler.print_status()

    print("\nAll Request Scheduler tests: PASS")


if __name__ == "__main__":
    main()
