#!/usr/bin/env bash
# Closed-loop SR5 GPU qualification; NOT a GraspNet/RGB-D dataset benchmark.
# Run on the 3090 server with the existing SRNew / Isaac Lab environment.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
source_dir="${RAL_SR5_SOURCE:-}"
source_slot=0
repeats=2
min_rate=1.0
worlds_csv="8,32,128,512"
while (( $# )); do
    case "$1" in
        --source) source_dir="$2"; shift 2 ;;
        --source-slot) source_slot="$2"; shift 2 ;;
        --worlds) worlds_csv="$2"; shift 2 ;;
        --repeats) repeats="$2"; shift 2 ;;
        --min-rate) min_rate="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash isaac/run_sr5_benchmark.sh [--source DIR] [--source-slot 0] [--worlds 8,32,128,512] [--repeats 2] [--min-rate 1.0]"
            exit 0 ;;
        *) echo "Unknown argument: $1"; exit 2 ;;
    esac
done
[[ "$source_slot" =~ ^[0-9]+$ && "$repeats" =~ ^[1-9][0-9]*$ && "$worlds_csv" =~ ^[1-9][0-9]*(,[1-9][0-9]*)*$ ]] || { echo "Invalid slot/repeats/worlds"; exit 2; }
# Prefer the exact old known-positive case previously used for 512-world
# trace replay. The original experiment archive is not committed to Git.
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
if [[ -z "$source_dir" ]]; then
    for root in "$platform/RAL_Isaac" "$platform/RAL_Isaac_local_archive" "$checkout" /data/RAL/RAL_Isaac_local_archive; do
        for rel in isaac/runs/m1_cad_03/direct_000 isaac/runs/m4_direct_multiview_01/direct_000 runs/m1_cad_03/direct_000; do
            if valid_source "$root/$rel"; then source_dir="$root/$rel"; break 2; fi
        done
    done
fi
if [[ -z "$source_dir" ]]; then
    echo "A previous physical positive snapshot is required; no synthetic success will be substituted."
    echo "Supply --source /path/to/m1_cad_03/direct_000 (result.json, initial.pt, episode_initial_states.npz)."
    echo "Search: find '$platform' -path '*/m1_cad_03/direct_000/result.json' -print"
    exit 2
fi
source_dir="$(cd -- "$source_dir" && pwd -P)"
valid_source "$source_dir" || { echo "No recorded physical positive for source slot $source_slot in $source_dir"; exit 2; }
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
echo "Frozen source: $source_dir (slot $source_slot)"
git -C "$checkout" rev-parse HEAD > "$run/git_revision.txt"
printf '%s\n' "$source_dir" > "$run/source.txt"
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
    bash "$checkout/isaac/run_3090.sh" gpu-audit --closed-loop --source "$source_dir" --source-slot "$source_slot" --worlds "$n" --repeats "$repeats" --min-success-rate "$min_rate" --out "$out" 2>&1 | tee "$run/worlds_${n}.log"
    rc=${PIPESTATUS[0]}
    set -e
    cleanup
    python3 "$checkout/isaac/sr5_benchmark_report.py" "$run" > "$run/benchmark_summary.json"
    if (( rc != 0 )); then
        echo "Qualification failed at $n worlds (exit $rc). Larger scales were NOT run."
        echo "Inspect $run/benchmark_summary.json and $run/worlds_${n}.log"
        exit "$rc"
    fi
    python3 - "$out/summary.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
assert s["status"]=="PASS" and not s["action_trace_replay"], s
PY
done
echo "Scale ladder completed. See $run/benchmark_summary.json"
