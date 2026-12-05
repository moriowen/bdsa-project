#!/bin/bash
# One-time setup on the ICE login node. Run from the deployed workspace:
#   bash sweep/ice_setup.sh
# Builds the pinned runtime (main/REPRODUCE.md section 4) in $BDSA_VENV and restores
# the Factory Git identity (section 3). Home holds the venv because scratch is full.
set -euo pipefail
WS="$(cd "$(dirname "$0")/.." && pwd)"
BDSA_VENV="${BDSA_VENV:-$HOME/bdsa-venv}"
WHEELS="${WHEELS:-$HOME/bdsa-wheels}"
module load gcc/12.3.0 cuda/12.1.1 python/3.11.9
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/tmp/$USER-pip-cache}"
if [ ! -x "$BDSA_VENV/bin/python" ]; then
  python3 -m venv "$BDSA_VENV"
  "$BDSA_VENV/bin/python" -m pip install -q pip==24.3.1
  "$BDSA_VENV/bin/python" -m pip install -q --no-deps torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
  "$BDSA_VENV/bin/python" -m pip install -q --no-deps -r "$WS/ice/requirements-runtime.lock.txt"
  "$BDSA_VENV/bin/python" -m pip install -q --no-deps "$WHEELS/flash_attn-2.6.3-cp311-cp311-linux_x86_64.whl" \
      "$WHEELS/tiny_pkg-0.0.0-cp311-cp311-linux_x86_64.whl"
  "$BDSA_VENV/bin/python" -m pip check
fi
"$BDSA_VENV/bin/python" -c 'import platform, torch, transformers; print(platform.python_version(), torch.__version__, transformers.__version__)'
F="$WS/vendor/KVCache-Factory"
if [ ! -d "$F/.git" ]; then
  git -C "$F" init -q
  git -C "$F" remote add origin https://github.com/Zefan-Cai/KVCache-Factory.git
  git -C "$F" fetch -q --depth=1 origin 94255b6fe5127117f2e7f3b6d7ca7bd155ba9ab0
  git -C "$F" reset -q --mixed FETCH_HEAD
fi
git -C "$F" checkout -q -- .   # the repo copy omits Factory data files; restore them from the pinned commit
git -C "$F" diff --exit-code HEAD -- >/dev/null && echo "factory clean at $(git -C "$F" rev-parse HEAD)"
cd "$WS" && "$BDSA_VENV/bin/python" run_pilot.py --config ice/main_config.json --method snapkv --validate-only | tail -c 300
echo SETUP-OK
