#!/usr/bin/env bash
# Build the environment the PySR worker runs in (src/srbf/worker/models/pysr_worker.py, docs/models.md#pysr).
#
#   scripts/envs/build_pysr_env.sh <prefix>          e.g. scripts/envs/build_pysr_env.sh "$SRBF_ROOT/envs/pysr"
#
# What it builds, all inside <prefix> (nothing outside it is written except uv's cache):
#
#   <prefix>/python              the interpreter to name in a config (`python:`): it points juliacall at the Julia,
#                                project and depot below, offline, and runs <prefix>/bin/python
#   <prefix>/bin/python          a Python 3.13 virtual environment with pysr 2.3.0 (pysr-requirements.txt, exactly)
#   <prefix>/julia-1.12.7/       the official Julia 1.12.7 binaries, checked against their published SHA-256
#   <prefix>/julia_env/          the Julia project: pysr/Project.toml and pysr/Manifest.toml (SymbolicRegression.jl
#                                2.4.0 and every dependency at the version the Manifest records)
#   <prefix>/julia_depot/        the Julia depot (packages, compiled caches) of this environment alone
#
# The build checks that the environment holds exactly the lock's packages (check_lock.py), that the Manifest is still
# the shipped one, byte for byte, after juliacall's first import, and ends with a smoke fit through the worker.
#
# Run PySR in this environment only through <prefix>/python. <prefix>/bin/python without its settings lets juliapkg
# resolve a Julia project of its own, outside this layout.
#
# Needs uv (https://docs.astral.sh/uv/; UV=... to choose), curl, tar and sha256sum.
set -euo pipefail

PREFIX=${1:?usage: build_pysr_env.sh <prefix>}
PREFIX=$(realpath -m "$PREFIX")
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
UV=${UV:-$(command -v uv || true)}
PYTHON_VERSION=3.13.13
JULIA_VERSION=1.12.7
JULIA_URL=https://julialang-s3.julialang.org/bin/linux/x64/1.12/julia-1.12.7-linux-x86_64.tar.gz
JULIA_SHA256=4e7e9e776634d24835250de67cde39b0d4af15bc432eb20697e6be6c28ea69e8
MANIFEST_SHA256=281e812da5eb43a073943d4e22d60262974a25d6bb63608defd4ba87fb3b8f4d

if [ -e "$PREFIX" ]; then
    echo "$PREFIX exists; remove it first" >&2
    exit 1
fi
if [ -z "$UV" ]; then
    echo "uv is not on PATH; install it or set UV" >&2
    exit 1
fi
echo "$MANIFEST_SHA256  $HERE/pysr/Manifest.toml" | sha256sum --check --quiet

echo ">>> Python $PYTHON_VERSION environment"
"$UV" venv --quiet --python "$PYTHON_VERSION" "$PREFIX"
"$UV" pip install --quiet --python "$PREFIX/bin/python" --no-deps -r "$HERE/pysr-requirements.txt"
"$PREFIX/bin/python" "$HERE/check_lock.py" "$HERE/pysr-requirements.txt"

echo ">>> Julia $JULIA_VERSION"
TARBALL="$PREFIX/julia-$JULIA_VERSION-linux-x86_64.tar.gz"
curl --fail --silent --show-error --location -o "$TARBALL" "$JULIA_URL"
echo "$JULIA_SHA256  $TARBALL" | sha256sum --check --quiet
tar -xzf "$TARBALL" -C "$PREFIX"
rm "$TARBALL"
JULIA="$PREFIX/julia-$JULIA_VERSION/bin/julia"
test "$("$JULIA" --startup-file=no -e 'print(VERSION)')" = "$JULIA_VERSION"

echo ">>> the Julia project (SymbolicRegression.jl from the Manifest) in a depot of its own"
mkdir -p "$PREFIX/julia_env" "$PREFIX/julia_depot"
cp "$HERE/pysr/Project.toml" "$HERE/pysr/Manifest.toml" "$PREFIX/julia_env/"
export JULIA_DEPOT_PATH="$PREFIX/julia_depot"
export PYTHON_JULIAPKG_EXE="$JULIA"
export PYTHON_JULIAPKG_PROJECT="$PREFIX/julia_env"
export JULIA_CONDAPKG_BACKEND=Null
"$JULIA" --startup-file=no --project="$PREFIX/julia_env" -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'

# The interpreter a config names. Julia's own libraries first, for this process tree only: where the system's
# libstdc++ is older than Julia 1.12 needs, juliacall would load the system's and fail.
cat > "$PREFIX/python" <<EOF
#!/usr/bin/env bash
export JULIA_DEPOT_PATH="$PREFIX/julia_depot"
export PYTHON_JULIAPKG_EXE="$JULIA"
export PYTHON_JULIAPKG_PROJECT="$PREFIX/julia_env"
export PYTHON_JULIAPKG_OFFLINE=yes
export JULIA_CONDAPKG_BACKEND=Null
export LD_LIBRARY_PATH="$PREFIX/julia-$JULIA_VERSION/lib/julia\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
exec "$PREFIX/bin/python" "\$@"
EOF
chmod +x "$PREFIX/python"

echo ">>> first import through juliacall, and the Manifest after it"
# Online once, so that juliapkg records the project as resolved; it must not change the Manifest.
PYTHON_JULIAPKG_OFFLINE=no "$PREFIX/python" - <<'EOF'
import pysr
from pysr.julia_import import jl, SymbolicRegression  # noqa: F401  (loads the package the way a fit does)

julia, sr = jl.seval("string(VERSION)"), jl.seval("string(pkgversion(SymbolicRegression))")
print("julia", julia, "| pysr", pysr.__version__, "| SymbolicRegression", sr)
assert (julia, pysr.__version__, sr) == ("1.12.7", "2.3.0", "2.4.0"), (julia, pysr.__version__, sr)
EOF
echo "$MANIFEST_SHA256  $PREFIX/julia_env/Manifest.toml" | sha256sum --check --quiet

echo ">>> smoke fit through the worker"
"$PREFIX/python" - "$HERE/../../src/srbf/worker/models/pysr_worker.py" <<'EOF'
import importlib.util
import sys

import numpy as np

spec = importlib.util.spec_from_file_location("pysr_worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
options = {"niterations": 20, "timeout_in_seconds": 300}
state = worker.load(options)
rng = np.random.default_rng(0)
X = rng.uniform(1.0, 5.0, size=(200, 2))
y = 2.5 * X[:, 0] * X[:, 1] + 1.0
result = worker.fit(X.tolist(), y.tolist(), x_val=[], variables=["a", "b"], meta={}, options=options, state=state)
print("info:", worker.info(state))
print("answer:", result["expression"])
assert "error" not in result and result["candidates"], result
EOF

"$PREFIX/bin/python" "$HERE/check_lock.py" "$HERE/pysr-requirements.txt"
echo ">>> done: $PREFIX/python runs PySR 2.3.0 on Julia $JULIA_VERSION"
