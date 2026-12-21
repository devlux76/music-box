#!/usr/bin/env bash
# music-box: one command to start.
#
#   ./start.sh            YuE2 on this Mac (Apple Silicon) through MLX
#   ./start.sh --mock     no model: short test tones, to try the app anywhere
#   ./start.sh --official the official PyTorch pipeline (NVIDIA GPU machine;
#                         install the YuE repo into the active Python first)
#
# Extra options go to the server, e.g. ./start.sh --port 9000
# Choose the model size with MUSICBOX_VARIANT=8bit|4bit|bf16 (default 8bit).
set -euo pipefail
cd "$(dirname "$0")"

BACKEND=mlx
EXTRA=()
for arg in "$@"; do
  case "$arg" in
    --mock) BACKEND=mock ;;
    --official) BACKEND=official ;;
    *) EXTRA+=("$arg") ;;
  esac
done

pick_python() {
  for c in python3.13 python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
      echo "$c"; return 0
    fi
  done
  return 1
}
PY="${PYTHON:-$(pick_python || true)}"
if [ -z "$PY" ]; then
  echo "music-box needs Python 3.9 or newer. On a Mac: brew install python@3.12" >&2
  exit 1
fi

case "$BACKEND" in
  mock)
    exec "$PY" -m server --backend mock --open ${EXTRA[@]+"${EXTRA[@]}"}
    ;;
  official)
    exec "$PY" -m server --backend official --open ${EXTRA[@]+"${EXTRA[@]}"}
    ;;
  mlx)
    if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
      echo "The MLX backend needs an Apple Silicon Mac. To try the app here, run: ./start.sh --mock" >&2
      exit 1
    fi
    if [ ! -x .venv/bin/python ]; then
      echo "Setting up a private Python environment in .venv (once)…"
      "$PY" -m venv .venv
    fi
    # shellcheck disable=SC1091
    source .venv/bin/activate
    if [ ! -f .venv/.music-box-deps ] || [ server/requirements-mlx.txt -nt .venv/.music-box-deps ]; then
      python -m pip install --quiet --upgrade pip
      python -m pip install --quiet -r server/requirements-mlx.txt
      touch .venv/.music-box-deps
    fi
    VARIANT="${MUSICBOX_VARIANT:-8bit}"
    python -m server.setup_model --variant "$VARIANT"
    exec python -m server --backend mlx --variant "$VARIANT" --open ${EXTRA[@]+"${EXTRA[@]}"}
    ;;
esac
