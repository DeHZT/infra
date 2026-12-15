import torch
import torch.nn.functional as F

from miniinfer.runtime.model_runner.qwen2 import MiniQwen


@torch.inference_mode()
def main():

    engine = MiniQwen()
    ids = engine.encode("What is CUDA?")

    for backend in ["torch", "cuda"]:

        engine.backend = backend
        engine.reset_cache()

        actual = engine.forward(ids).float()

        expected = engine.model(
            input_ids=ids,
            use_cache=False,
        ).logits[:, -1:, :].float()

        compare("Prefill", backend, actual, expected)

        next_id = expected[:, -1].argmax(
            dim=-1, keepdim=True
        )

        # 检查 KV Cache Decode
        actual = engine.forward(next_id).float()

        full_ids = torch.cat(
            [ids, next_id], dim=-1
        )

        expected = engine.model(
            input_ids=full_ids,
            use_cache=False,
        ).logits[:, -1:, :].float()

        compare("Decode", backend, actual, expected)


def compare(stage, backend, actual, expected):

    cosine = F.cosine_similarity(
        actual.flatten(),
        expected.flatten(),
        dim=0,
    ).item()

    max_error = (
        actual - expected
    ).abs().max().item()

    same_token = (
        actual.argmax(-1) == expected.argmax(-1)
    ).all().item()

    print(f"\n{stage} / {backend}")
    print("Logits cosine similarity:", cosine)
    print("Max absolute error:", max_error)
    print("Same top-1 token:", same_token)

    assert torch.isfinite(actual).all()
    assert cosine > 0.999


if __name__ == "__main__":
    main()
