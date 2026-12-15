#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.10.0+cu128 torchvision==0.25.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -m pip install -r environment/requirements-ml.txt
.venv/bin/python - <<'PY'
import torch, torchvision
assert torch.__version__ == '2.10.0+cu128'
assert torchvision.__version__ == '0.25.0+cu128'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'CUDA BF16 unavailable'
print(torch.cuda.get_device_name(0))
PY
