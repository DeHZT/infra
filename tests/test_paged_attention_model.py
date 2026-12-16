import argparse

import torch
import torch.nn.functional as F

from miniinfer.runtime.model_runner.qwen2 import MiniQwen


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--backend",
        choices=["torch", "cuda"],
        default="cuda",
    )

    args = parser.parse_args()

    engine = MiniQwen(
        backend=args.backend,
        max_seq_len=128,
        block_size=16,
    )

    ids = engine.encode(
        "What is CUDA?"
    )[:, :17].contiguous()

    decode_ids = engine.encode(
        "Explain GPU parallel computing."
    ).repeat(1, 32)[:, :32].contiguous()

    results = {}

    for mode in [
        "dynamic",
        "preallocated",
        "paged",
        "paged_cuda",
    ]:

        print("\nCache mode:", mode)

        engine.set_cache_mode(mode)

        if mode in ("paged", "paged_cuda"):

            pointers = (
                engine.pool.k_cache.data_ptr(),
                engine.pool.v_cache.data_ptr(),
            )

        logits = engine.forward(ids)

        outputs = [
            logits.float().cpu()
        ]

        if mode in ("paged", "paged_cuda"):

            # Occupy an intermediate physical block.
            # This forces non-contiguous allocation.

            engine.pool.reserve(
                "guard_request",
                16,
            )

        for i in range(32):

            token = decode_ids[:, i:i + 1]

            logits = engine.forward(token)

            outputs.append(
                logits.float().cpu()
            )

        assert engine.position == 49

        results[mode] = outputs

        print("Cache position:", engine.position)

        if mode in ("paged", "paged_cuda"):

            table = engine.pool.get_block_table(
                engine.request_id
            )

            print("Block table:", table)

            assert table == [0, 1, 3, 4]

            assert pointers == (
                engine.pool.k_cache.data_ptr(),
                engine.pool.v_cache.data_ptr(),
            )

            print("Non-contiguous blocks: PASS")
            print("GPU pointer stable: PASS")

            engine.pool.free_request(
                "guard_request"
            )

            engine.reset_cache()

            assert (
                engine.pool.manager.num_free_blocks
                == engine.pool.num_blocks
            )

            print("Block release: PASS")

    # Compare every step, not just the final logits.

    reference = results["dynamic"]

    for mode in [
        "preallocated",
        "paged",
        "paged_cuda",
    ]:

        similarities = []

        for ref, actual in zip(
            reference,
            results[mode],
        ):

            cosine = F.cosine_similarity(
                ref.flatten(),
                actual.flatten(),
                dim=0,
            ).item()

            similarities.append(cosine)

        minimum = min(similarities)

        print(
            f"\n{mode} minimum cosine: "
            f"{minimum:.8f}"
        )

        assert minimum > 0.999

    # Compare against original Hugging Face model.

    full_ids = torch.cat(
        [ids, decode_ids],
        dim=1,
    )

    hf_logits = engine.model(
        input_ids=full_ids,
        use_cache=False,
    ).logits[:, -1:, :].float().cpu()

    cosine = F.cosine_similarity(
        hf_logits.flatten(),
        results["paged_cuda"][-1].flatten(),
        dim=0,
    ).item()

    print(
        f"Hugging Face reference cosine: "
        f"{cosine:.8f}"
    )

    assert cosine > 0.999

    print("\nAll PagedAttention model tests: PASS")


if __name__ == "__main__":
    main()
