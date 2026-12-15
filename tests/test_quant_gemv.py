import torch
import pytest

from miniinfer.quantization.quant_linear import QuantLinear


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("k,n", [
    (65, 127),
    (896, 896),
    (896, 4864),
    (4864, 896),
])
@pytest.mark.parametrize("bias", [False, True])
@torch.inference_mode()
def test_quant_gemv(bits, k, n, bias, monkeypatch):

    torch.manual_seed(42)

    linear = torch.nn.Linear(
        k, n,
        bias=bias,
        device="cuda",
        dtype=torch.float16,
    )

    quant = QuantLinear(
        linear, bits=bits, group_size=64
    )

    x = torch.randn(
        1, 1, k,
        device="cuda",
        dtype=torch.float16,
    )

    monkeypatch.setenv("MINIINFER_FUSED", "0")
    expected = quant(x)

    monkeypatch.setenv("MINIINFER_FUSED", "1")
    actual = quant(x)

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-3,
        atol=2e-3,
    )
