#!/usr/bin/env bash
# Install srbf into an environment so that it runs from this folder (pip install --no-deps -e), and check that it does.
#
#   scripts/envs/install_srbf.sh [--need-commit] PYTHON      e.g. scripts/envs/install_srbf.sh "$SRBF_ROOT/envs/srbf/bin/python"
#
# build_runner_env.sh calls it. The environment holds a link to this folder: when the checkout moves to another commit,
# the next run uses that commit's code, and its result file names the commit. srbf's dependencies have to be installed
# already (build_runner_env.sh takes them from a lock). It stops with an error when PYTHON imports srbf from anywhere
# but this folder. A source archive holds no commit: srbf is installed, and the output says that results will name none;
# with --need-commit that is an error too. PYTHONPATH is not read: the environment has to find srbf by itself.
set -euo pipefail

NEED=no
if [ "${1:-}" = --need-commit ]; then NEED=yes; shift; fi
if [ $# -ne 1 ]; then
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
fi
PY=$1
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)

"$PY" -m pip install --no-input --quiet --no-deps -e "$REPO"
cd /
"$PY" -E - "$REPO" "$NEED" <<'PYTHON'
import sys
from pathlib import Path

import srbf
from srbf.provenance import git_provenance, repo_root

repo, package = Path(sys.argv[1]).resolve(), Path(srbf.__file__).resolve().parent
if package != repo / "src" / "srbf":
    sys.exit(f"error: {sys.executable} imports srbf from {package}, not from {repo / 'src' / 'srbf'}")
commit = git_provenance()["commit"] if repo_root(package) == repo else None
if commit:
    print(f"srbf runs from {package}, commit {commit}")
elif sys.argv[2] == "yes":
    sys.exit(f"error: {repo} is not a git clone, so results would name no commit of srbf")
else:
    print(f"srbf runs from {package}. This folder is not a git clone: results made with it name no commit of srbf, "
          "only its version. Clone the repository with git if they should")
PYTHON
