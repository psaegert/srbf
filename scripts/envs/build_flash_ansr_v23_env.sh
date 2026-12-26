#!/usr/bin/env bash
# Build the environment the v23 worker runs in (src/srbf/worker/models/flash_ansr_v23_worker.py,
# docs/models.md#flash-ansr-v23): the stack the ICML 2026 paper's checkpoints were released with.
#
#   scripts/envs/build_flash_ansr_v23_env.sh PREFIX     e.g. scripts/envs/build_flash_ansr_v23_env.sh "$SRBF_ROOT/envs/flash-ansr-0.4.5"
#
# The script creates a virtual environment with Python 3.13 (PYTHON=... to choose the interpreter; by default
# python3.13 on PATH, else the one uv finds) and installs the recipe next to it, flash-ansr-0.4.5-requirements.txt,
# without resolving anything: flash-ansr 0.4.5, SimpliPy 0.2.12 and torch 2.13.0 for CUDA 13.0, from PyTorch's index.
# It checks the environment (pip check, the lock) and installs the checkpoint's SimpliPy engine, dev_7-3, into
# PREFIX/cache, where the release config points the worker (XDG_CACHE_HOME, HF_HOME, with HF_HUB_OFFLINE=1): SimpliPy
# 0.2.12 reads an engine's manifest from Hugging Face on every load, and a compute node without a network loads it
# from there. It needs a network; then it reports whether torch sees a GPU.
set -euo pipefail

if [ $# -ne 1 ]; then
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
PREFIX=$(realpath -m "$1")
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECIPE="$HERE/flash-ansr-0.4.5-requirements.txt"
ENGINE=dev_7-3
if [ -e "$PREFIX" ]; then
    echo "error: $PREFIX exists; choose a new prefix or remove it first" >&2
    exit 1
fi
if [ -z "${PYTHON:-}" ]; then
    PYTHON=$(command -v python3.13 || { command -v uv >/dev/null && uv python find 3.13; } || true)
fi
if [ -z "$PYTHON" ]; then
    echo "error: no Python 3.13 found; set PYTHON" >&2
    exit 1
fi

"$PYTHON" -m venv "$PREFIX"
PY="$PREFIX/bin/python"
"$PY" -m pip install --no-input --quiet --upgrade "pip==25.3"
"$PY" -m pip install --no-input --quiet --no-deps --extra-index-url https://download.pytorch.org/whl/cu130 -r "$RECIPE"
"$PY" -m pip check
"$PY" "$HERE/check_lock.py" "$RECIPE"
export XDG_CACHE_HOME="$PREFIX/cache" HF_HOME="$PREFIX/cache/huggingface"
"$PY" -c "import simplipy; simplipy.SimpliPyEngine.load('$ENGINE', install=True)"
HF_HUB_OFFLINE=1 "$PY" - "$ENGINE" <<'PYEOF'
import importlib.metadata as metadata
import sys

import simplipy
import torch

simplipy.SimpliPyEngine.load(sys.argv[1])       # offline, from PREFIX/cache
assert metadata.version("flash-ansr") == "0.4.5" and metadata.version("simplipy") == "0.2.12"
print("flash-ansr v23 environment ready: flash-ansr 0.4.5, simplipy 0.2.12, engine", sys.argv[1], "loads offline | torch",
      torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      f"({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "(the worker runs on the CPU)")
PYEOF
