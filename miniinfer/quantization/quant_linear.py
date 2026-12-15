import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantLinear(nn.Module):

    def __init__(self, linear, bits=4, group_size=64):
        super().__init__()

        if bits not in (4, 8):
            raise ValueError("Only INT4 and INT8 supported")

        if group_size <= 0 or group_size % 2:
            raise ValueError("Invalid group size")

        self.bits = bits
        self.group_size = group_size
        self.in_features = linear.in_features
        self.out_features = linear.out_features

        w = linear.weight.detach().float()

        # Padding，保证可以按 Group 划分
        pad = (-self.in_features) % group_size
        w = F.pad(w, (0, pad))

        w = w.reshape(
            self.out_features, -1, group_size
        )

        # Group-wise 对称量化
        qmax = 127 if bits == 8 else 7

        scale = (
            w.abs().amax(dim=-1, keepdim=True)
            / qmax
        ).clamp_min(1e-8)

        q = (w / scale).round().clamp(
            -qmax, qmax
        ).to(torch.int8)

        if bits == 4:
            # 每个 uint8 存储两个 INT4 权重
            q = (q + 8).to(torch.uint8)

            q = (
                q[..., 0::2]
                | (q[..., 1::2] << 4)
            ).contiguous()

        self.register_buffer("qweight", q)
        self.register_buffer(
            "scale", scale.to(torch.float16)
        )

        self.register_buffer(
            "bias",
            None if linear.bias is None
            else linear.bias.detach().clone()
        )

    def dequantize(self):

        q = self.qweight

        if self.bits == 4:
            low = q & 0x0F
            high = q >> 4

            q = torch.stack(
                (low, high), dim=-1
            ).flatten(-2)

            q = q.to(torch.float16) - 8
        else:
            q = q.to(torch.float16)

        w = q * self.scale

        w = w.reshape(
            self.out_features, -1
        )

        return w[:, :self.in_features].contiguous()

    def forward(self, x):

        # Decode: fused quantized GEMV
        if (
            os.environ.get("MINIINFER_FUSED", "0") == "1"
            and x.is_cuda
            and x.dtype == torch.float16
            and x.numel() == self.in_features
        ):
            import miniinfer_cuda as ops

            return ops.quant_gemv(
                x.contiguous(),
                self.qweight,
                self.scale,
                self.bias if self.bias is not None else self.scale,
                self.bias is not None,
                self.bits,
                self.group_size,
            )

        # Prefill: dequantize + PyTorch GEMM
        w = self.dequantize().to(x.dtype)

        return F.linear(x, w, self.bias)


@torch.inference_mode()
def quantize_model(module, bits=4, group_size=64):

    count = 0

    for name, child in list(module.named_children()):

        if isinstance(child, nn.Linear):

            setattr(
                module,
                name,
                QuantLinear(child, bits, group_size)
            )

            count += 1

        else:
            count += quantize_model(
                child, bits, group_size
            )

    return count
