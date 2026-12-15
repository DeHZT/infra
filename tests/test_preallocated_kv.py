import torch
import torch.nn.functional as F

from miniinfer.runtime.model_runner.qwen2 import MiniQwen


@torch.inference_mode()
def main():

    engine = MiniQwen(
        backend="torch",
        max_seq_len=256,
    )

    ids = engine.encode("What is CUDA?")

    # 记录 KV Cache 显存地址
    pointers = [
        x.data_ptr()
        for x in engine.k_cache + engine.v_cache
    ]

    # Prefill
    prefill_logits = engine.forward(ids)

    assert engine.position == ids.shape[1]

    next_id = prefill_logits[:, -1].argmax(
        dim=-1, keepdim=True
    )

    # Decode
    decode_logits = engine.forward(next_id)

    assert engine.position == ids.shape[1] + 1

    # 原始 Qwen 完整前向作为参考
    full_ids = torch.cat(
        [ids, next_id], dim=-1
    )

    reference = engine.model(
        input_ids=full_ids,
        use_cache=False,
    ).logits[:, -1:, :]

    # Logits 对比
    cosine = F.cosine_similarity(
        decode_logits.float().flatten(),
        reference.float().flatten(),
        dim=0,
    ).item()

    # 检查缓存地址
    new_pointers = [
        x.data_ptr()
        for x in engine.k_cache + engine.v_cache
    ]

    assert pointers == new_pointers
    assert cosine > 0.999

    print("\n========== Preallocated KV Cache ==========")
    print("Prompt length:", ids.shape[1])
    print("Cache position:", engine.position)
    print("Logits cosine similarity:", cosine)
    print("Cache pointer stable: PASS")
    print("Prefill + Decode: PASS")


if __name__ == "__main__":
    main()
