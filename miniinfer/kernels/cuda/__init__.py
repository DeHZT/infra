try:
    from miniinfer_cuda import reduce_sum as cuda_reduce_sum
    _EXTENSION_IMPORT_ERROR = None
except ImportError as exc:
    _EXTENSION_IMPORT_ERROR = exc

    def cuda_reduce_sum(*args, **kwargs):
        raise ImportError(
            "The Mini-InferenceLab CUDA extension is not built. "
            "Run `pip install -v -e . --no-build-isolation` from the repository root."
        ) from _EXTENSION_IMPORT_ERROR

__all__ = ["cuda_reduce_sum"]
