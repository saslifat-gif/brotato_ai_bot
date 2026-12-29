#!/bin/bash
# The two optional helpers enable Godot scene and native collision tests.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$PWD/.venv/runtime-tools:$PWD/.venv/bin:$PATH"
if [[ -f "$PWD/.venv/runtime-tools/separation.so" ]]; then
    export BROTATO_NATIVE_DLL="$PWD/.venv/runtime-tools/separation.so"
fi
exec .venv/bin/python -m pytest -o addopts= -q -rs "$@"
