import pytest
import torch
import miniinfer_cuda as ops

torch.set_float32_matmul_precision("highest")


@pytest.mark.parametrize("m,n,k", [
    (16, 16, 16),
    (127, 129, 65),
    (1, 1536, 1536),
    (128, 1536, 1536),
    (512, 512, 512),
    (1024, 1024, 1024),
])
def test_gemm(m, n, k):
    torch.manual_seed(42)

    a = torch.randn(m, k, device="cuda")
    b = torch.randn(k, n, device="cuda")

    actual = ops.gemm(a, b)
    expected = a @ b

    torch.testing.assert_close(
        actual,
        expected,
        rtol=2e-4,
        atol=2e-3
    )
