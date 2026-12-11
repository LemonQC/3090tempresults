#!/usr/bin/env bash
# Qualified native physics + lightweight external depth scale ladder.
# No training, no automatic dependency installation, no state-bank labels.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
worlds="128,512,1024,2048"
steps=40
chunk=16
backend=cuda
asset=gomp_seen_007
reference_only=0
for arg in "$@"; do
    case "$arg" in
        --worlds=*) worlds="${arg#*=}" ;;
        --steps=*) steps="${arg#*=}" ;;
        --chunk=*) chunk="${arg#*=}" ;;
        --backend=*) backend="${arg#*=}" ;;
        --asset=*) asset="${arg#*=}" ;;
        --reference-only) reference_only=1 ;;
        *) echo "Usage: bash isaac/run_ral_vector_benchmark.sh [--reference-only] [--worlds=128,512,1024,2048] [--steps=40] [--chunk=16] [--backend=cuda|gl] [--asset=gomp_seen_007]"; exit 2 ;;
    esac
done
[[ "$worlds" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ && "$steps" =~ ^[1-9][0-9]*$ && "$chunk" =~ ^[1-9][0-9]*$ ]] || exit 2
[[ "$backend" == cuda || "$backend" == gl ]] || exit 2
IFS=, read -ra ladder <<< "$worlds"
for n in "${ladder[@]}"; do (( n<=2048 )) || exit 2; done
(( steps<=1000 && chunk<=64 )) || exit 2
root="$checkout/unified_4090/vector_benchmark"
mkdir -p "$root"
run="$(mktemp -d "$root/run_$(date -u +%Y%m%dT%H%M%S)_XXXXXX")"
git -C "$checkout" rev-parse HEAD > "$run/git_revision.txt"
printf '%s\n' "$asset" > "$run/asset.txt"
echo "Vector benchmark: $run"
# Use the same installed runtime as run_3090.sh. No package upgrades.
(
    unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
    source "$platform/scripts/common.sh"
    export PYTHONPATH="$checkout/isaac:${PYTHONPATH:-}"
    "$PYTHON" "$checkout/isaac/test_ral_depth_observation.py" --cuda --backend "$backend"
) 2>&1 | tee "$run/observation_tests.log"
monitor_pid=""
cleanup() {
    if [[ -n "$monitor_pid" ]]; then
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
        monitor_pid=""
    fi
}
trap cleanup EXIT
qualify() {
    local name="$1" n="$2"
    shift 2
    local out="$run/$name" rc
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 500 > "$run/${name}_gpu.csv" 2>"$run/${name}_gpu_error.txt" &
        monitor_pid=$!
    fi
    set +e
    bash "$checkout/isaac/run_3090.sh" gpu-visual --worlds "$n" --visual-steps "$steps" --visual-asset "$asset" --render-chunk "$chunk" --raster-backend "$backend" --out "$out" "$@" 2>&1 | tee "$run/${name}.log"
    rc=${PIPESTATUS[0]}
    set -e
    cleanup
    # Isaac shutdown can return 0 after errors. The verdict is authoritative.
    if (( rc != 0 )) || ! python3 - "$out/summary.json" <<'PY'
import json,sys
try:
    s=json.load(open(sys.argv[1]))
    ok=s.get("protocol")=="ral_vector_visual_benchmark_v1" and s.get("status")=="PASS"
except (OSError,ValueError):
    ok=False
sys.exit(0 if ok else 1)
PY
    then
        echo "FAILED: $name (process exit $rc); inspect $out and $run/$name.log" >&2
        return 1
    fi
}
qualify reference 8 --visual-reference
if (( reference_only )); then
    echo "Native depth qualification completed: $run/reference"
    exit 0
fi
for n in "${ladder[@]}"; do
    qualify "worlds_$n" "$n" --visual-calibration "$run/reference/depth_calibration.json"
done
echo "Vector benchmark completed: $run"
