import argparse

import torch
import torch.nn.functional as F

from miniinfer.runtime.model_runner.qwen2 import MiniQwen
from miniinfer.quantization.quant_linear import quantize_model


def memory():
    return torch.cuda.memory_allocated() / 1024**2


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--bits", type=int,
        choices=[16, 8, 4], default=16
    )

    parser.add_argument(
        "--group-size", type=int, default=64
    )

    parser.add_argument(
        "--max-tokens", type=int, default=128
    )

    args = parser.parse_args()

    engine = MiniQwen(backend="cuda")

    prompt = "请解释什么是CUDA。"

    ids = engine.encode(prompt)

    # 保存 FP16 Logits 作为精度参考
    ref = engine.forward(ids).float()
    engine.reset_cache()

    before = memory()

    if args.bits != 16:

        count = quantize_model(
            engine.model.model.layers,
            bits=args.bits,
            group_size=args.group_size
        )

        print("Quantized linear layers:", count)

    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    after = memory()

    print("\n========== Weight Quantization ==========")

    print("Weight bits:", args.bits)
    print("Group size:", args.group_size)
    print(f"Before: {before:.2f} MiB")
    print(f"After:  {after:.2f} MiB")

    print(
        f"Allocated memory reduction: "
        f"{(1-after/before)*100:.2f}%"
    )

    actual = engine.forward(ids).float()

    cosine = F.cosine_similarity(
        actual.flatten(),
        ref.flatten(),
        dim=0
    ).item()

    print("Logits cosine similarity:", cosine)

    print(
        "Same top-1:",
        actual.argmax(-1).item()
        == ref.argmax(-1).item()
    )

    del ref, actual

    engine.reset_cache()

    # Warmup
    engine.forward(ids)
    torch.cuda.synchronize()
    engine.reset_cache()

    torch.cuda.reset_peak_memory_stats()

    text = engine.generate(
        prompt, args.max_tokens
    )

    print("\nGenerated text:")
    print(text)


if __name__ == "__main__":
    main()
