import pytest

torch = pytest.importorskip("torch")

if not torch.cuda.is_available():
    pytest.skip("CUDA GPU is required for this test module", allow_module_level=True)

from miniinfer.kernels.cuda import cuda_reduce_sum


@pytest.mark.parametrize("n", [1, 127, 1024, 65537, 1_000_003, 8_000_000])
def test_reduce_sum_matches_torch(n):
    x = torch.randn(n, device="cuda", dtype=torch.float32)
    actual = cuda_reduce_sum(x)
    expected = torch.sum(x).reshape(1)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-3)


def test_reduce_sum_non_contiguous_input():
    x = torch.randn(512, 256, device="cuda", dtype=torch.float32)[:, ::2]
    assert not x.is_contiguous()

    actual = cuda_reduce_sum(x)
    expected = torch.sum(x).reshape(1)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-3)


def test_reduce_sum_rejects_wrong_dtype():
    x = torch.randn(1024, device="cuda", dtype=torch.float16)
    with pytest.raises(RuntimeError, match="float32"):
        cuda_reduce_sum(x)
