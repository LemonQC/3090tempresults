#!/usr/bin/env bash
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
export PYTHONPATH="$ROOT/research/GOMP_SR5:$ROOT/hardware/sr5:$ROOT/research/sr5:$ROOT:$checkout/isaac:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 SRNEW_KIT_ARGS="$KIT_ARGS" RAL_CHECKOUT="$checkout" SRNEW_ROOT="$ROOT"
export OPENSSL_CONF="$ROOT/envs/gomp/ssl/openssl.cnf"
cd "$ROOT/GOMP"
exec "$PYTHON" -P -m ral3090 "$@"
