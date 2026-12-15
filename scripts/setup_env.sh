#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-mini-inference-lab}"

if ! command -v conda >/dev/null 2>&1; then
  echo "Conda was not found. Install Miniconda/Anaconda and initialize your shell first."
  exit 1
fi

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "Conda environment '$ENV_NAME' already exists; leaving it unchanged."
else
  conda create -n "$ENV_NAME" python=3.10 -y
fi

conda run -n "$ENV_NAME" python -m pip install --upgrade pip setuptools wheel
conda run -n "$ENV_NAME" python -m pip install -r requirements-dev.txt

echo
echo "Environment '$ENV_NAME' is prepared."
echo "Next: activate it, install a PyTorch build compatible with your driver/toolkit,"
echo "check scripts/check_env.py, then build the CUDA extension."
