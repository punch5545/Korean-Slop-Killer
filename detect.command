#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec .venv/bin/python scripts/detect_local.py
