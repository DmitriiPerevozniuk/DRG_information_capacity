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

use_uv=false
if [[ ! -x .venv/bin/python ]]; then
    if ! "$python_bin" -m venv .venv; then
        if command -v uv >/dev/null 2>&1; then
            rm -rf .venv
            uv venv --python "$python_bin" .venv
            use_uv=true
        else
            echo "Failed to create .venv. Install python3-venv or the uv tool." >&2
            exit 1
        fi
    fi
elif ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
    if command -v uv >/dev/null 2>&1; then
        rm -rf .venv
        uv venv --python "$python_bin" .venv
        use_uv=true
    else
        echo "The existing .venv has no pip. Remove it and install python3-venv." >&2
        exit 1
    fi
fi

if [[ "$use_uv" == true ]]; then
    uv pip install --python .venv/bin/python -r "$requirements"
else
    .venv/bin/python -m pip install --upgrade pip
    .venv/bin/python -m pip install -r "$requirements"
fi
.venv/bin/python -m unittest -v
.venv/bin/python portable_run.py --dry-run --N 40 --T 20 --dt 0.1

echo "Environment ready: $PWD/.venv"
