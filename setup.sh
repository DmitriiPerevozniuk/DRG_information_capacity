#!/usr/bin/env bash
set -euo pipefail

python_bin="${PYTHON:-python3}"
requirements="requirements.txt"
if [[ "${1:-}" == "--locked" ]]; then
    requirements="requirements-lock.txt"
elif [[ $# -gt 0 ]]; then
    echo "Usage: $0 [--locked]" >&2
    exit 2
fi

"$python_bin" - <<'PY'
import sys
if not ((3, 11) <= sys.version_info[:2] <= (3, 13)):
    raise SystemExit(
        f"Python 3.11-3.13 is required; found {sys.version.split()[0]}")
PY

if [[ ! -x .venv/bin/python ]]; then
    if ! "$python_bin" -m venv .venv; then
        echo "Failed to create .venv. On Debian/Ubuntu install python3-venv." >&2
        exit 1
    fi
fi

.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r "$requirements"
.venv/bin/python -m unittest -v
.venv/bin/python portable_run.py --dry-run --N 40 --T 20 --dt 0.1

echo "Environment ready: $PWD/.venv"
