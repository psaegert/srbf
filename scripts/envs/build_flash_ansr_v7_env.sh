#!/usr/bin/env bash
# Build the environment the v7 worker runs in (src/srbf/worker/models/flash_ansr_v7_worker.py,
# docs/models.md#flash-ansr-v7): the stack of the master's thesis that published psaegert/flash-ansr-v7.0.
#
#   scripts/envs/build_flash_ansr_v7_env.sh PREFIX     e.g. scripts/envs/build_flash_ansr_v7_env.sh "$SRBF_ROOT/envs/flash-ansr-v7"
#
# The script creates a virtual environment with Python 3.12.8 (PYTHON=... to choose the interpreter; by default the
# one uv finds or installs) and installs the recipe next to it, flash-ansr-v7-requirements.txt, without resolving
# anything. It adds the thesis's operators package, nsrops (flash-ansr's nsrops/ at commit 166d028), and puts the
# model's own code, flash-ansr's src/ at commit 6453f75 (the commit that published v7.0), under
# PREFIX/code/flash-ansr-6453f75/src, which the worker reads through PYTHONPATH (the release config sets it). Both
# trees come from GitHub's archives of their commits and are checked against the digests of their files below. NLTK's
# wordnet goes to PREFIX/nltk_data (NLTK_DATA). Then the script checks the environment (pip check; the lock, nsrops
# as a source package) and reports whether torch sees a GPU. It needs a network; a compute node without one runs the
# built environment. If uv's Python finds no CA certificates, set SSL_CERT_FILE to the system's bundle.
set -euo pipefail

if [ $# -ne 1 ]; then
    sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
PREFIX=$(realpath -m "$1")
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RECIPE="$HERE/flash-ansr-v7-requirements.txt"
FLASH_ANSR_COMMIT=6453f7522e9adbc958c671907c547e2a789ca590
NSROPS_COMMIT=166d0281463f6e7ba306986865eb87df68a00f47
# Each digest is the SHA-256 of the tree's "sha256  ./path" lines, one per file, sorted by path (tree_digest below).
FLASH_ANSR_SRC_DIGEST=29fd2e6fca1923b0e7a847b6866487de566a0b56ba89fda24bc092cb5a8ca2d6
NSROPS_DIGEST=c4ddb4f15abb2b0f58f8cf33ab6d33107799386ced40031608541e1935805564
if [ -e "$PREFIX" ]; then
    echo "error: $PREFIX exists; choose a new prefix or remove it first" >&2
    exit 1
fi
if [ -z "${PYTHON:-}" ]; then
    command -v uv >/dev/null || { echo "error: no uv to find Python 3.12.8; set PYTHON" >&2; exit 1; }
    PYTHON=$(uv python find 3.12.8 2>/dev/null || { uv python install 3.12.8 >&2 && uv python find 3.12.8; })
fi
"$PYTHON" -c 'import sys; assert sys.version.split()[0] == "3.12.8", sys.version' \
    || { echo "error: $PYTHON is not Python 3.12.8" >&2; exit 1; }

tree_digest() {
    (cd "$1" && find . -type f ! -path '*/__pycache__/*' | LC_ALL=C sort | while read -r f; do
        printf '%s  %s\n' "$(sha256sum "$f" | cut -d' ' -f1)" "$f"
    done) | sha256sum | cut -d' ' -f1
}
fetch() {   # COMMIT FOLDER DESTINATION DIGEST: FOLDER of flash-ansr at COMMIT, checked, to DESTINATION
    local tmp
    tmp=$(mktemp -d "$PREFIX/.fetch.XXXXXX")
    curl -fsSL "https://github.com/psaegert/flash-ansr/archive/$1.tar.gz" | tar -xz -C "$tmp"
    mkdir -p "$(dirname "$3")"
    mv "$tmp/flash-ansr-$1/$2" "$3"
    rm -rf "$tmp"
    if [ "$(tree_digest "$3")" != "$4" ]; then
        echo "error: $3 is not flash-ansr's $2 at $1 (its files' digest differs)" >&2
        exit 1
    fi
    echo "$3: flash-ansr's $2 at $1, digest checked"
}

"$PYTHON" -m venv "$PREFIX"
PY="$PREFIX/bin/python"
"$PY" -m pip install --no-input --quiet --upgrade "pip==25.3"
"$PY" -m pip install --no-input --quiet --no-deps -r "$RECIPE"
fetch "$NSROPS_COMMIT" nsrops "$PREFIX/code/nsrops-166d028" "$NSROPS_DIGEST"
"$PY" -m pip install --no-input --quiet --no-deps "$PREFIX/code/nsrops-166d028"
fetch "$FLASH_ANSR_COMMIT" src "$PREFIX/code/flash-ansr-6453f75/src" "$FLASH_ANSR_SRC_DIGEST"
"$PY" -m nltk.downloader -q -d "$PREFIX/nltk_data" wordnet omw-1.4
[ -e "$PREFIX/nltk_data/corpora/wordnet.zip" ] || { echo "error: NLTK's wordnet did not arrive" >&2; exit 1; }
"$PY" -m pip check
"$PY" "$HERE/check_lock.py" "$RECIPE" --source nsrops
PYTHONPATH="$PREFIX/code/flash-ansr-6453f75/src" NLTK_DATA="$PREFIX/nltk_data" "$PY" - "$PREFIX" <<'PYEOF'
import sys

import flash_ansr
import nsrops
import torch

code = sys.argv[1] + "/code/flash-ansr-6453f75/src/"
assert flash_ansr.__file__.startswith(code), f"flash_ansr is read from {flash_ansr.__file__}, not {code}"
assert torch.__version__ == "2.5.1+cu124", torch.__version__
print("flash-ansr v7 environment ready: Python", sys.version.split()[0], "| flash-ansr code", code, "| torch",
      torch.__version__, "| CUDA available:", torch.cuda.is_available(),
      f"({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "(the worker runs on the CPU)")
PYEOF
