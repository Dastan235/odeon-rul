#!/usr/bin/env bash
# ODEon - local launch for macOS and Linux.  Run:  bash run_mac_linux.sh
set -e
cd "$(dirname "$0")"

# Supported Python versions: 3.10 - 3.13 (newer versions have no ready-made packages yet)
CHECK='import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)'

# Remove an environment created earlier with an unsupported Python version
if [ -x .venv/bin/python ] && ! .venv/bin/python -c "$CHECK" 2>/dev/null; then
  echo "Removing the old environment made with an unsupported Python version..."
  rm -rf ./.venv
fi

PY=""
for cand in python3.12 python3.11 python3.13 python3.10 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "$CHECK" 2>/dev/null; then PY="$cand"; break; fi
done
if [ -z "$PY" ]; then
  echo "A suitable Python was not found. ODEon needs Python 3.10, 3.11, 3.12 or 3.13."
  echo "Newer versions (3.14 and later) do not work yet."
  echo "macOS: download \"Python 3.12.x\" from https://www.python.org/downloads/macos/"
  echo "Ubuntu/Debian: sudo apt install python3.12 python3.12-venv   (or python3 python3-venv)"
  exit 1
fi

if [ ! -x .venv/bin/python ]; then
  echo "Creating a separate Python environment in the .venv folder ($PY)..."
  "$PY" -m venv .venv || { echo "Could not create the environment (Ubuntu/Debian: sudo apt install python3-venv)"; exit 1; }
fi

if [ ! -f .venv/installed.flag ]; then
  echo "First launch: installing libraries (about 300 MB, 3-10 minutes)..."
  .venv/bin/python -m pip install --upgrade pip
  if [ "$(uname)" = "Darwin" ]; then
    .venv/bin/python -m pip install torch
  else
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
  fi
  .venv/bin/python -m pip install --prefer-binary -r app/requirements.txt
  touch .venv/installed.flag
fi

echo
echo "Starting ODEon. The browser will open at http://127.0.0.1:7860"
echo "To stop the app, press Ctrl+C."
echo
.venv/bin/python app/app.py
