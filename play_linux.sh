#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src:$PWD"
export DISPLAY=:41
export XAUTHORITY="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/steam-display/Xauthority"
export DRI_PRIME=pci-0000_01_00_0
unset MESA_LOADER_DRIVER_OVERRIDE
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nouveau_icd.json
if [[ -f "$PWD/.venv/runtime-tools/separation.so" && -z "${BROTATO_NATIVE_DLL:-}" ]]; then
    export BROTATO_NATIVE_DLL="$PWD/.venv/runtime-tools/separation.so"
fi
unset WAYLAND_DISPLAY
exec .venv/bin/python -u -m v4.live_linux "$@"
