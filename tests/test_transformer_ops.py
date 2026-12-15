import pytest
import torch
import miniinfer_cuda as ops


@pytest.mark.parametrize("n", [127, 1024, 65537, 1048576])
def test_reduce_v2(n):
    torch.manual_seed(42)
    x = torch.randn(n, device="cuda")

    torch.testing.assert_close(
        ops.reduce_sum_v2(x),
        x.sum().reshape(1),
        rtol=2e-4,
        atol=3e-3,
    )


@pytest.mark.parametrize("hidden", [127, 1024, 1536, 4096])
def test_softmax(hidden):
    x = torch.randn(32, hidden, device="cuda") * 10

    torch.testing.assert_close(
        ops.softmax(x),
        torch.softmax(x, dim=-1),
        rtol=1e-5,
        atol=1e-6,
    )


@pytest.mark.parametrize("hidden", [127, 1024, 1536, 4096])
def test_rmsnorm(hidden):
    x = torch.randn(32, hidden, device="cuda")
    w = torch.randn(hidden, device="cuda")
    eps = 1e-6

    ref = x * torch.rsqrt(
        x.square().mean(dim=-1, keepdim=True) + eps
    ) * w

    torch.testing.assert_close(
        ops.rmsnorm(x, w, eps),
        ref,
        rtol=1e-5,
        atol=1e-6,
    )
