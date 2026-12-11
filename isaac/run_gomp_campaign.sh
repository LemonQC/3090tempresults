#!/usr/bin/env bash
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$checkout/isaac:${PYTHONPATH:-}"
export SRNEW_ROOT="$ROOT"
# The isolated collector sources the same runtime itself. No installation.
exec "$PYTHON" "$checkout/isaac/run_gomp_campaign.py" "$@"
