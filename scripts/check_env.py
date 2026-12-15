import os
import shutil
import subprocess
import sys

print("=== Mini-InferenceLab environment check ===")
print("Python:", sys.version.replace("\n", " "))
print("Platform:", sys.platform)
print("CUDA_HOME env:", os.environ.get("CUDA_HOME", "<not set>"))
print("nvcc path:", shutil.which("nvcc") or "<not found>")

if shutil.which("nvcc"):
    result = subprocess.run(
        ["nvcc", "--version"], capture_output=True, text=True, check=False
    )
    print("nvcc version output:")
    print(result.stdout.strip() or result.stderr.strip())

try:
    import torch
    print("PyTorch:", torch.__version__)
    print("PyTorch CUDA runtime:", torch.version.cuda)
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("Compute capability:", torch.cuda.get_device_capability(0))
    try:
        from torch.utils.cpp_extension import CUDA_HOME
        print("PyTorch CUDA_HOME:", CUDA_HOME)
    except Exception as exc:
        print("Could not query PyTorch CUDA_HOME:", repr(exc))
except ImportError:
    print("PyTorch: NOT INSTALLED")
