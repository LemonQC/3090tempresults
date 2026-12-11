#!/usr/bin/env bash
# Closed-loop SR5 GPU qualification; NOT a GraspNet/RGB-D dataset benchmark.
# Run on the 3090 server with the existing SRNew / Isaac Lab environment.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
source_dir="${RAL_SR5_SOURCE:-}"
source_slot=0
force_fixture=0
repeats=2
min_rate=1.0
worlds_csv="8,32,128,512"
while (( $# )); do
    case "$1" in
        --source) source_dir="$2"; shift 2 ;;
        --source-slot) source_slot="$2"; shift 2 ;;
        --fixture) force_fixture=1; shift ;;
        --worlds) worlds_csv="$2"; shift 2 ;;
        --repeats) repeats="$2"; shift 2 ;;
        --min-rate) min_rate="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash isaac/run_sr5_benchmark.sh [--fixture | --source DIR] [--source-slot 0] [--worlds 8,32,128,512] [--repeats 2] [--min-rate 1.0]"
            exit 0 ;;
        *) echo "Unknown argument: $1"; exit 2 ;;
    esac
done
[[ "$source_slot" =~ ^[0-9]+$ && "$repeats" =~ ^[1-9][0-9]*$ && "$worlds_csv" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || { echo "Invalid slot/repeats/worlds"; exit 2; }
# Default to a standalone physical fixture. Historical positive replay is
# optional and remains available through --source or RAL_SR5_SOURCE.
valid_source() {
    [[ -f "$1/result.json" && -f "$1/initial.pt" && -f "$1/episode_initial_states.npz" ]] || return 1
    python3 - "$1/result.json" "$source_slot" <<'PY'
import json,sys
try:
    rows=json.load(open(sys.argv[1]))["rows"]
    assert any(r["slot"]==int(sys.argv[2]) and r["label"]==1 and any(t["label"]==1 for t in r["trials"]) for r in rows)
except Exception:
    sys.exit(1)
PY
}
source_args=()
if (( force_fixture )); then
    source_dir=""
fi
if [[ -n "$source_dir" ]]; then
    source_dir="$(cd -- "$source_dir" && pwd -P)"
    valid_source "$source_dir" || { echo "No recorded physical positive for source slot $source_slot in $source_dir"; exit 2; }
    source_args=(--source "$source_dir" --source-slot "$source_slot")
else
    [[ "$source_slot" == 0 ]] || { echo "Fixture has no recorded source slot"; exit 2; }
fi
IFS=, read -r -a worlds <<< "$worlds_csv"
prev=0
for n in "${worlds[@]}"; do
    (( n>prev && n<=512 )) || { echo "World counts must increase and be <=512"; exit 2; }
    prev="$n"
done
root="$checkout/unified_4090/sr5_benchmark"
mkdir -p "$root"
run="$(mktemp -d "$root/run_$(date -u +%Y%m%dT%H%M%S)_XXXXXX")"
echo "Benchmark: $run"
if [[ -n "$source_dir" ]]; then
    echo "Frozen source: $source_dir (slot $source_slot)"
else
    echo "Input: physical calibration box (unverified until actual grasp succeeds)"
fi
git -C "$checkout" rev-parse HEAD > "$run/git_revision.txt"
printf '%s\n' "${source_dir:-PROCEDURAL_PHYSICAL_FIXTURE}" > "$run/source.txt"
# Math/shape/negative-control unit tests use the same runtime as the simulator.
# Do not modify the environment or install any dependencies.
(
    unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
    source "$platform/scripts/common.sh"
    "$PYTHON" "$checkout/isaac/test_ral_dls_motion.py"
) 2>&1 | tee "$run/dls_unit_test.txt"
monitor_pid=""
cleanup() {
    if [[ -n "$monitor_pid" ]]; then kill "$monitor_pid" 2>/dev/null || true; wait "$monitor_pid" 2>/dev/null || true; monitor_pid=""; fi
}
trap cleanup EXIT
for n in "${worlds[@]}"; do
    out="$run/worlds_$n"
    echo "==== Independent closed-loop physical grasp: $n worlds x $repeats ===="
    if command -v nvidia-smi >/dev/null; then
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits -lms 500 > "$run/worlds_${n}_gpu.csv" 2>"$run/worlds_${n}_gpu_error.txt" &
        monitor_pid=$!
    fi
    set +e
    bash "$checkout/isaac/run_3090.sh" gpu-audit --closed-loop "${source_args[@]}" --worlds "$n" --repeats "$repeats" --min-success-rate "$min_rate" --out "$out" 2>&1 | tee "$run/worlds_${n}.log"
    rc=${PIPESTATUS[0]}
    set -e
    cleanup
    python3 "$checkout/isaac/sr5_benchmark_report.py" "$run" > "$run/benchmark_summary.json"
    # Some Kit shutdown paths return 0 despite a Python qualification
    # failure. Require the explicit on-disk verdict as well as process status.
    if (( rc != 0 )) || ! python3 - "$out/summary.json" <<'PY'
import json,sys
try:
    with open(sys.argv[1]) as f:
        s=json.load(f)
    ok=s.get("status")=="PASS" and not s.get("action_trace_replay",True)
except (OSError,ValueError):
    ok=False
sys.exit(0 if ok else 1)
PY
    then
        echo "Qualification failed at $n worlds (process exit $rc). Larger scales were NOT run."
        echo "Inspect $out/settling_*.json, $run/benchmark_summary.json and $run/worlds_${n}.log"
        exit 1
    fi
done
echo "Scale ladder completed. See $run/benchmark_summary.json"
