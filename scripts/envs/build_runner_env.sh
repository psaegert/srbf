#!/usr/bin/env bash
# Build an environment srbf itself runs methods in: the runner (every worker method's answer passes through it), or the
# runner with E2E or NeSymReS, which run inside it (docs/models.md#e2e, docs/models.md#nesymres).
#
#   scripts/envs/build_runner_env.sh [--need-commit] PREFIX [runner|e2e|nesymres]   e.g. scripts/envs/build_runner_env.sh "$SRBF_ROOT/envs/e2e" e2e
#
# KIND (default runner) names the lock next to this script: srbf-runner-requirements.txt, e2e-requirements.txt or
# nesymres-requirements.txt, every package with its exact version, installed without resolving anything. srbf runs from
# the folder this script is in (install_srbf.sh: an editable install and its check), so the environment follows a
# checkout to another commit; with --need-commit the build stops when that folder is not a git clone, whose results name
# no commit. E2E's and NeSymReS's code comes from their repositories at a pinned commit, patched as docs/models.md
# describes (E2E also the authors' sympytorch fork, at the commit patch_symbolicregression.py names), each installed in
# editable mode from its clone under PREFIX/src and without its dependencies. The build then checks the environment (pip
# check; check_lock.py: every package at the lock's version, none missing, none extra) and imports the method; any step
# that fails stops the build. The script creates a virtual environment with Python 3.13 (PYTHON=... to choose the
# interpreter) and needs the network for the clones. The checkpoints are separate downloads (docs/models.md).
set -euo pipefail

E2E_COMMIT=c4144c99d078dd611795338e24fb3da49a32b9d8        # facebookresearch/symbolicregression, 2022-11-13
NESYMRES_COMMIT=92d7c46c0417aeb76ecebcac982b8ccf1a3f8860   # SymposiumOrganization/NeuralSymbolicRegressionThatScales, 2021-08-08

NEED=()
if [ "${1:-}" = --need-commit ]; then NEED=(--need-commit); shift; fi
if [ $# -lt 1 ] || [ $# -gt 2 ]; then
    sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
PREFIX=$(realpath -m "$1")
KIND=${2:-runner}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
case "$KIND" in
    runner) LOCK="$HERE/srbf-runner-requirements.txt" ;;
    e2e | nesymres) LOCK="$HERE/$KIND-requirements.txt" ;;
    *) echo "error: KIND is runner, e2e or nesymres, not '$KIND'" >&2; exit 2 ;;
esac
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
PIP=("$PY" -m pip install --no-input --quiet --no-deps)
"$PY" -m pip install --no-input --quiet --upgrade "pip==25.3"
"${PIP[@]}" -r "$LOCK"
"$HERE/install_srbf.sh" "${NEED[@]}" "$PY"
SOURCES=(--source srbf)
SMOKE="import srbf, srbf.config, srbf.fit, srbf.model_pins, torch"

if [ "$KIND" = e2e ]; then
    git clone --quiet https://github.com/facebookresearch/symbolicregression "$PREFIX/src/symbolicregression"
    git -C "$PREFIX/src/symbolicregression" checkout --quiet "$E2E_COMMIT"
    "$PY" "$REPO/scripts/patch_symbolicregression.py" "$PREFIX/src/symbolicregression"
    SYMPYTORCH_COMMIT=$(sed -n 's/^SYMPYTORCH_COMMIT = "\([0-9a-f]\{40\}\)"$/\1/p' "$REPO/scripts/patch_symbolicregression.py")
    [ -n "$SYMPYTORCH_COMMIT" ] || { echo "error: no SYMPYTORCH_COMMIT in patch_symbolicregression.py" >&2; exit 1; }
    "${PIP[@]}" "git+https://github.com/pakamienny/sympytorch.git@$SYMPYTORCH_COMMIT"
    "${PIP[@]}" -e "$PREFIX/src/symbolicregression"
    SOURCES+=(--source e2e-symbolicregression --source sympytorch)
    SMOKE+="; import symbolicregression, numexpr, sympytorch"
elif [ "$KIND" = nesymres ]; then
    git clone --quiet https://github.com/SymposiumOrganization/NeuralSymbolicRegressionThatScales "$PREFIX/src/nesymres"
    git -C "$PREFIX/src/nesymres" checkout --quiet "$NESYMRES_COMMIT"
    "$PY" "$REPO/scripts/patch_nesymres.py" "$PREFIX/src/nesymres"
    "${PIP[@]}" -e "$PREFIX/src/nesymres/src"
    "$PY" "$REPO/scripts/patch_typing_io.py"   # after the last install of Hydra, OmegaConf and ANTLR
    SOURCES+=(--source nesymres)
    SMOKE+="; import nesymres.architectures.model, hydra, omegaconf, pytorch_lightning"
fi

"$PY" -m pip check
"$PY" "$HERE/check_lock.py" "$LOCK" "${SOURCES[@]}"
"$PY" -c "$SMOKE
import importlib.metadata as metadata
print('$KIND environment ready: srbf', metadata.version('srbf'), 'simplipy', metadata.version('simplipy'), 'torch',
      torch.__version__, '| CUDA available:', torch.cuda.is_available())"
