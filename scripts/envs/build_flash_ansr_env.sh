#!/usr/bin/env bash
# Build the environment the Flash-ANSR worker runs in (src/srbf/worker/models/flash_ansr_worker.py,
# docs/models.md#flash-ansr). srbf never imports flash-ansr: a config runs a checkpoint with
# `type: flash_ansr_worker` and `python:` set to this environment's interpreter.
#
#   scripts/envs/build_flash_ansr_env.sh PREFIX [VERSION]   e.g. scripts/envs/build_flash_ansr_env.sh "$SRBF_ROOT/envs/flash-ansr-0.19.1"
#
# VERSION (default 0.19.1, which the published T8 checkpoints were trained with) names the recipe next to this
# script, flash-ansr-VERSION-requirements.txt: every package with its exact version, installed without resolving
# anything. The script creates a virtual environment with Python 3.13 (PYTHON=... to choose the interpreter; default
# python3.13 on PATH, else the one uv finds), installs the recipe, checks it (pip check, the versions it got) and
# reports whether torch sees a GPU. The checkpoints come from Hugging Face (docs/models.md lists the repositories and
# their pinned revisions); scripts/smoke_worker_env.sh runs one through srbf.
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
PREFIX=$(realpath -m "$1")
VERSION=${2:-0.19.1}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECIPE="$HERE/flash-ansr-$VERSION-requirements.txt"
if [ ! -f "$RECIPE" ]; then
    echo "error: no recipe for flash-ansr $VERSION ($RECIPE); the recipes are:" >&2
    ls "$HERE"/flash-ansr-*-requirements.txt >&2
    exit 1
fi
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
"$PY" -m pip install --no-input --quiet --no-deps -r "$RECIPE"
"$PY" -m pip check
"$PY" "$HERE/check_lock.py" "$RECIPE"
"$PY" - "$RECIPE" <<'PYEOF'
import importlib.metadata as metadata
import sys

pins = {}
for line in open(sys.argv[1]):
    line = line.split("#")[0].strip()
    if line:
        name, _, version = line.partition("==")
        pins[name] = version
wrong = {name: (version, metadata.version(name)) for name, version in pins.items() if metadata.version(name) != version}
if wrong:
    sys.exit(f"the environment does not have the recipe's versions (pinned, installed): {wrong}")

import flash_ansr
import simplipy
import torch

print("flash-ansr environment ready: flash-ansr", metadata.version("flash-ansr"), "simplipy", simplipy.__version__,
      "torch", torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      f"({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "(the worker runs on the CPU)")
PYEOF
