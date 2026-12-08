#!/usr/bin/env bash
# Build the environment the Operon worker runs in (src/srbf/worker/models/operon_worker.py, docs/models.md#operon).
#
#   scripts/envs/build_operon_env.sh <prefix>        e.g. scripts/envs/build_operon_env.sh "$SRBF_ROOT/envs/operon"
#
# A Python 3.12 virtual environment with pyoperon 0.6.1 and the exact package list next to it
# (operon-requirements.txt), installed without resolving anything. The build checks that the environment holds
# exactly the lock's packages (check_lock.py) and ends with a smoke fit through the worker.
#
# Needs uv (https://docs.astral.sh/uv/; UV=... to choose).
set -euo pipefail

PREFIX=${1:?usage: build_operon_env.sh <prefix>}
PREFIX=$(realpath -m "$PREFIX")
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UV=${UV:-$(command -v uv || true)}
PYTHON_VERSION=3.12.13

if [ -e "$PREFIX" ]; then
    echo "$PREFIX exists; remove it first" >&2
    exit 1
fi
if [ -z "$UV" ]; then
    echo "uv is not on PATH; install it or set UV" >&2
    exit 1
fi

"$UV" venv --quiet --python "$PYTHON_VERSION" "$PREFIX"
"$UV" pip install --quiet --python "$PREFIX/bin/python" --no-deps -r "$HERE/operon-requirements.txt"
"$PREFIX/bin/python" "$HERE/check_lock.py" "$HERE/operon-requirements.txt"

"$PREFIX/bin/python" - "$HERE/../../src/srbf/worker/models/operon_worker.py" <<'EOF'
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("operon_worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
options = {"max_evaluations": 20_000, "seed": 0}
state = worker.load(options)
rng = np.random.default_rng(0)
X = rng.uniform(1.0, 5.0, size=(200, 2))
y = 2.5 * X[:, 0] * X[:, 1] + 1.0
result = worker.fit(X.tolist(), y.tolist(), x_val=[], variables=["a", "b"], meta={}, options=options, state=state)
print("info:", worker.info(state))
print("answer:", result["expression"])
assert "error" not in result and result["candidates"], result
EOF
echo ">>> done: $PREFIX/bin/python runs pyoperon 0.6.1"
