from setuptools import find_packages, setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
    CUDA_HOME,
)

if CUDA_HOME is None:
    raise RuntimeError(
        "CUDA Toolkit was not found. Please set CUDA_HOME."
    )

setup(
    name="mini-inference-lab",
    version="0.2.0",

    packages=find_packages(),

    ext_modules=[
        CUDAExtension(
            name="miniinfer_cuda",

            sources=[
                "miniinfer/kernels/cuda/reduce_sum.cu",
                "miniinfer/kernels/cuda/transformer_ops.cu",
                "miniinfer/kernels/cuda/gemm.cu",
                "miniinfer/kernels/cuda/quant_gemv.cu"
            ],

            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "-lineinfo"],
            },
        )
    ],

    cmdclass={
        "build_ext": BuildExtension
    },
)
