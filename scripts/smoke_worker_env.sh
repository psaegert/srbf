#!/usr/bin/env bash
# The manual smoke of the Flash-ANSR worker environment (docs/adapters.md#the-flash-ansr-worker-environment). No CI
# job builds a worker environment; run this by hand whenever a recipe (scripts/envs/flash-ansr-*-requirements.txt) or
# the worker (src/srbf/worker/models/flash_ansr_worker.py) changes.
#
#   scripts/smoke_worker_env.sh PREFIX [VERSION]     e.g. scripts/smoke_worker_env.sh "$SRBF_ROOT/envs/flash-ansr-0.19.1"
#
# Run it from srbf's own environment (its `python` on PATH, or SRBF_PYTHON=...). It
#   1. builds the worker environment at PREFIX with scripts/envs/build_flash_ansr_env.sh PREFIX VERSION (default
#      0.19.1), unless PREFIX already holds one, and checks that its flash-ansr is VERSION;
#   2. fetches the smallest reference checkpoint, psaegert/flash-ansr-v25.0-T8-3M at a pinned revision, into
#      SMOKE_MODEL (default ~/.cache/srbf/smoke/flash-ansr-v25.0-T8-3M) unless it is there, and checks its weights'
#      SHA256;
#   3. runs the worker's own tests inside the worker environment, against its flash-ansr
#      (scripts/smoke/test_flash_ansr_worker_in_env.py); pytest and the metric packages srbf imports (zss, six,
#      editdistance) come from a throwaway directory, so the environment itself is not changed;
#   4. runs the checkpoint through srbf's subprocess adapter, srbf's side in srbf's environment and the model in the
#      worker's, on one warm-up problem on the CPU (scripts/smoke/test_flash_ansr_worker_real.py).
# It ends with "SMOKE PASSED" and exit code 0, or stops at the first failing step with a non-zero code.
set -euo pipefail

if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
PREFIX=$(realpath -m "$1")
VERSION=${2:-0.19.1}
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SRBF_PYTHON=${SRBF_PYTHON:-python}
MODEL_REPO=psaegert/flash-ansr-v25.0-T8-3M
MODEL_REVISION=d1324395d53191833e4b5927d3e5322aea902ade
MODEL_SHA256=6e5a6c1c927f17bcd564701ad925e0568e9fbcdc30127fa8c8bd220f73185d2e
MODEL=${SMOKE_MODEL:-$HOME/.cache/srbf/smoke/flash-ansr-v25.0-T8-3M}
SCRATCH=$(mktemp -d)
trap 'rm -rf "$SCRATCH"' EXIT

echo "== srbf's environment: $(command -v "$SRBF_PYTHON")"
"$SRBF_PYTHON" - <<'PYEOF'
import importlib.util
import sys

import srbf

if importlib.util.find_spec("flash_ansr") is not None:
    sys.exit("srbf's environment has flash-ansr installed; srbf never needs it, and the smoke must show that")
print("srbf", srbf.__version__, "without flash-ansr")
PYEOF

echo "== 1. the worker environment: $PREFIX (flash-ansr $VERSION)"
if [ ! -x "$PREFIX/bin/python" ]; then
    "$REPO/scripts/envs/build_flash_ansr_env.sh" "$PREFIX" "$VERSION"
fi
PY="$PREFIX/bin/python"
"$PY" -c "import importlib.metadata as m, sys; v = m.version('flash-ansr'); print('flash-ansr', v); sys.exit(0 if v == sys.argv[1] else 'not the recipe the smoke was asked for')" "$VERSION"

echo "== 2. the checkpoint: $MODEL_REPO@$MODEL_REVISION -> $MODEL"
if [ ! -f "$MODEL/model.safetensors" ]; then
    mkdir -p "$MODEL"
    "$PY" -c "import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" \
        "$MODEL_REPO" "$MODEL_REVISION" "$MODEL"
fi
echo "$MODEL_SHA256  $MODEL/model.safetensors" | sha256sum --check --quiet
echo "model.safetensors: SHA256 as pinned"

echo "== 3. the worker's tests inside its environment"
"$PY" -m pip install --no-input --quiet --no-deps --target "$SCRATCH/site" \
    "pytest==9.2.0" "pluggy==1.7.0" "iniconfig==2.3.1" "pygments==2.21.0" "zss==1.2.0" "six==1.17.0" "editdistance==0.8.1"
(cd "$SCRATCH" && PYTHONPATH="$REPO/src:$SCRATCH/site" "$PY" -m pytest -q -p no:cacheprovider --rootdir "$SCRATCH" \
    "$REPO/scripts/smoke/test_flash_ansr_worker_in_env.py")

echo "== 4. the checkpoint through srbf's subprocess adapter"
(cd "$SCRATCH" && SMOKE_WORKER_PYTHON="$PY" SMOKE_MODEL="$MODEL" SMOKE_FLASH_ANSR="$VERSION" \
    "$SRBF_PYTHON" -m pytest -q -p no:cacheprovider --rootdir "$SCRATCH" "$REPO/scripts/smoke/test_flash_ansr_worker_real.py")

echo "SMOKE PASSED: flash-ansr $VERSION in $PREFIX, $MODEL_REPO@${MODEL_REVISION:0:12}"
