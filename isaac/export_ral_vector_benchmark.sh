#!/usr/bin/env bash
# Export lightweight evidence, including failed reference comparisons.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="$checkout/unified_4090/vector_benchmark"
run="${1:-}"
if [[ -z "$run" ]]; then
    run="$(find "$root" -mindepth 1 -maxdepth 1 -type d -name 'run_*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
fi
[[ -n "$run" && -d "$run" ]] || { echo 'No vector benchmark run found' >&2; exit 2; }
run="$(cd -- "$run" && pwd -P)"
[[ "$run" == "$root"/run_* ]] || { echo 'Invalid benchmark run directory' >&2; exit 2; }
cd "$checkout"
dest="isaac/reports/vector_benchmark/$(basename "$run")"
mkdir -p "$dest"
python3 isaac/ral_vector_performance_report.py "$run" > "$dest/performance_report.json"
shopt -s nullglob
for f in "$run"/git_revision.txt "$run"/asset.txt "$run"/calibration_source.txt "$run"/observation_tests.log "$run"/*_gpu.csv "$run"/*_gpu_error.txt; do
    [[ ! -f "$f" ]] || cp "$f" "$dest/"
done
for f in "$run"/reference.log "$run"/worlds_*.log; do
    [[ ! -f "$f" ]] || tail -n 2000 "$f" > "$dest/$(basename "$f")"
done
for d in "$run"/reference "$run"/worlds_*; do
    [[ -d "$d" ]] || continue
    sub="$dest/$(basename "$d")"
    mkdir -p "$sub"
    for f in "$d"/summary.json "$d"/render_chunk_tuning.json "$d"/renderer_qualification.json "$d"/renderer_optimization.json "$d"/sampling_quality.json "$d"/depth_calibration.json "$d"/observation_contract.json "$d"/mesh_inventory.json "$d"/reference_metrics.json "$d"/reference_depth_*.npz "$d"/live_visual.json "$d"/error.log "$d"/object_batch.json; do
        [[ ! -f "$f" ]] || cp "$f" "$sub/"
    done
done
printf '%s\n' "$dest"
