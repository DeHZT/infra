# Development environment

Target: WSL2 Ubuntu 22.04, Python 3.10, one NVIDIA GPU.

## 1. Diagnose before installing

```bash
nvidia-smi
which nvcc || true
nvcc --version
python --version
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no GPU')"
```

Important distinctions:
- `nvidia-smi` reports driver capability; its CUDA Version field does not prove that `nvcc` is installed.
- A PyTorch CUDA wheel includes the runtime libraries it needs, but generally does not provide the local CUDA compiler (`nvcc`) required to build this extension.
- Build the extension with a locally installed CUDA Toolkit compatible with the CUDA version used by the installed PyTorch build.
- The initial GPU target is compute capability 8.6. Set `TORCH_CUDA_ARCH_LIST=8.6` for the RTX 3060 Laptop target.

## 2. Create a separate environment

```bash
conda create -n mini-inference-lab python=3.10 -y
conda activate mini-inference-lab
python -m pip install --upgrade pip setuptools wheel
```

Install PyTorch using the official PyTorch installation selector for the chosen OS, package manager, Python version, and CUDA runtime. Do not blindly reuse a wheel command from another machine.

Then:

```bash
pip install -r requirements-dev.txt
```

## 3. Configure CUDA Toolkit

If the Toolkit is installed at `/usr/local/cuda`:

```bash
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST=8.6
```

If installed in a versioned directory, set `CUDA_HOME` to that directory instead.

## 4. Build and test

```bash
python scripts/check_env.py
pip install -v -e . --no-build-isolation
pytest -q
python benchmarks/kernel_benchmark.py
```

If compilation fails, capture the full first error and the output of `scripts/check_env.py`. Do not randomly change PyTorch, CUDA, GCC, or compiler flags before identifying the mismatch.
