#!/usr/bin/env python3
"""Colab GPU smoke-test script (run via `colab exec -s phantom-smoke -f experiments/colab_smoke.py`)."""

import platform
import sys

import torch

print("Python:", sys.version.split()[0], "Arch:", platform.machine())
print("PyTorch:", torch.__version__, "CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn(512, 512, device="cuda" if torch.cuda.is_available() else "cpu")
print("Matmul checksum:", float((x @ x.T).mean()))
