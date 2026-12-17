import torch
import torch.nn.functional as F

from miniinfer.kernels.batched_paged_attention import (
    batched_paged_attention,
)

from miniinfer.runtime.model_runner.qwen2 import MiniQwen

from miniinfer.runtime.request_scheduler import (
    Request,
    RequestStatus,
)

from miniinfer.runtime.batched_model_runner import (
    BatchedModelRunner,
)

from miniinfer.runtime.continuous_scheduler import (
    ContinuousScheduler,
)


# =====================================
# 1. Kernel Correctness
# =====================================

@torch.inference_mode()
def test_kernel():

    lengths = [1, 17, 512, 2048]
    block_size = 16
    num_blocks = 256

    shape = (
        num_blocks, block_size, 2, 64
    )

    k = torch.randn(
        shape,
        device="cuda",
        dtype=torch.float16,
    )

    v = torch.randn_like(k)

    q = torch.randn(
        (4, 14, 1, 64),
        device="cuda",
        dtype=torch.float16,
    )

    permutation = torch.randperm(
        num_blocks
    ).tolist()

    tables = []
    cursor = 0

    for length in lengths:

        count = (
            length + block_size - 1
        ) // block_size

        table = permutation[
            cursor:cursor + count
        ]

        tables.append(table)

        cursor += count

    width = max(map(len, tables))

    gpu_tables = torch.tensor(
        [
            t + [-1] * (width - len(t))
            for t in tables
        ],
        dtype=torch.int32,
        device="cuda",
    )

    gpu_lengths = torch.tensor(
        lengths,
        dtype=torch.int32,
        device="cuda",
    )

    actual = batched_paged_attention(
        q,
        k,
        v,
        gpu_tables,
        gpu_lengths,
        max(lengths),
    )

    for i, length in enumerate(lengths):

        pos = torch.arange(
            length,
            device="cuda",
        )

        physical = gpu_tables[i].long()[
            pos // block_size
        ]

        offset = pos % block_size

        kr = k[
            physical, offset
        ].transpose(0, 1).unsqueeze(0)

        vr = v[
            physical, offset
        ].transpose(0, 1).unsqueeze(0)

        kr = kr.repeat_interleave(
            7, dim=1
        ).float()

        vr = vr.repeat_interleave(
            7, dim=1
        ).float()

        scores = (
            q[i:i + 1].float()
            @ kr.transpose(-1, -2)
        ) / 8.0

        expected = (
            torch.softmax(
                scores, dim=-1
            ) @ vr
        ).half()

        torch.testing.assert_close(
            actual[i:i + 1],
            expected,
            atol=2e-3,
            rtol=2e-3,
        )

        print(
            f"Kernel context {length}: PASS"
        )

    print("Batched CUDA kernel: PASS")


# =====================================
# 2. Model Logits Correctness
# =====================================

@torch.inference_mode()
def test_model(engine):

    runner = BatchedModelRunner(engine)

    prompts = [
        "你好",
        "请解释什么是CUDA。",
        "请详细介绍Transformer的工作原理。",
        "请比较GPU与CPU在并行计算方面的区别。",
    ]

    requests = []
    references = []

    # Produce serial references.

    for i, prompt in enumerate(prompts):

        engine.reset_cache()

        ids = engine.encode(prompt)

        logits = engine.forward(ids)

        token = logits[
            :, -1, :
        ].argmax(dim=-1).item()

        next_ids = torch.tensor(
            [[token]],
            device=engine.device,
        )

        reference = engine.forward(
            next_ids
        ).float().cpu()

        references.append(reference)

        request = Request(
            request_id=f"model_test_{i}",
            input_ids=ids,
            max_new_tokens=2,
        )

        request.generated_ids.append(token)

        requests.append(request)

    engine.reset_cache()

    # Initialize independent request caches.

    for request in requests:

        engine.request_id = request.request_id
        engine.position = 0
        engine._decode_plan = None

        engine.forward(
            request.input_ids
        )

        request.position = engine.position

    logits = runner.decode(
        requests
    ).float().cpu()

    for i, request in enumerate(requests):

        cosine = F.cosine_similarity(
            references[i].flatten(),
            logits[i:i + 1].flatten(),
            dim=0,
        ).item()

        assert cosine > 0.999

        assert request.position == (
            request.prompt_length + 1
        )

        print(
            f"Request {i} | "
            f"Prompt={request.prompt_length} | "
            f"Cosine={cosine:.8f} | PASS"
        )

        engine.pool.free_request(
            request.request_id
        )

    engine.request_id = "default_request"

    engine.reset_cache()

    assert engine.pool.manager.num_used_blocks == 0

    print("Batched model logits: PASS")


# =====================================
# 3. Continuous Scheduling
# =====================================

@torch.inference_mode()
def test_scheduler(engine):

    prompts = [
        ("请解释CUDA。", 8),
        ("什么是KV Cache？", 16),
        ("介绍Transformer。", 12),
        ("什么是模型量化？", 6),
    ]

    scheduler = ContinuousScheduler(
        engine,
        max_running_requests=2,
    )

    # Force fixed generation lengths for testing.
    scheduler.eos_ids = set()

    ids = [
        scheduler.submit(prompt, steps)
        for prompt, steps in prompts[:2]
    ]

    # Prefill first two requests.

    scheduler.step()

    assert len(scheduler.running) == 2

    a_blocks = set(
        scheduler.pool.get_block_table(ids[0])
    )

    b_blocks = set(
        scheduler.pool.get_block_table(ids[1])
    )

    assert a_blocks.isdisjoint(b_blocks)

    print("Request block isolation: PASS")

    # Submit new requests during generation.

    ids.extend([
        scheduler.submit(prompt, steps)
        for prompt, steps in prompts[2:]
    ])

    assert len(scheduler.waiting) == 2

    scheduler.run()

    for i, request_id in enumerate(ids):

        request = scheduler.finished[
            request_id
        ]

        assert request.status == (
            RequestStatus.FINISHED
        )

        assert len(request.generated_ids) == (
            prompts[i][1]
        )

        assert request.position == (
            request.prompt_length
            + prompts[i][1] - 1
        )

        print(
            f"{request_id} | "
            f"TTFT={request.ttft_ms:.2f} ms | "
            f"TPOT={request.tpot_ms:.2f} ms | PASS"
        )

    a = scheduler.finished[ids[0]]
    b = scheduler.finished[ids[1]]
    c = scheduler.finished[ids[2]]

    assert c.start_time >= a.finish_time
    assert c.start_time < b.finish_time

    assert scheduler.max_batch_size == 2

    assert scheduler.decode_tokens == (
        sum(steps for _, steps in prompts)
        - len(prompts)
    )

    assert scheduler.decode_batches < (
        scheduler.decode_tokens
    )

    assert not scheduler.waiting
    assert not scheduler.running

    assert (
        scheduler.pool.manager.num_free_blocks
        == scheduler.pool.num_blocks
    )

    print("Dynamic request admission: PASS")
    print("All blocks reclaimed: PASS")

    scheduler.print_batch_stats()


def main():

    torch.manual_seed(42)

    test_kernel()

    engine = MiniQwen(
        backend="cuda",
        cache_mode="paged_cuda",
        max_seq_len=4096,
        block_size=16,
    )

    test_model(engine)

    test_scheduler(engine)

    print("\nAll Continuous Batching tests: PASS")


if __name__ == "__main__":
    main()
