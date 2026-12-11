#!/usr/bin/env bash
# Copy only lightweight qualification evidence into the Git-tracked reports tree.
# Does not commit or push; the operator reviews and uploads it.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="$checkout/unified_4090/sr5_benchmark"
run="${1:-}"
if [[ -z "$run" ]]; then
    run="$(find "$root" -mindepth 1 -maxdepth 1 -type d -name 'run_*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
fi
[[ -n "$run" && -d "$run" ]] || { echo 'No benchmark run found' >&2; exit 2; }
run="$(cd -- "$run" && pwd -P)"
[[ "$run" == "$root"/run_* ]] || { echo 'Expected a run below sr5_benchmark' >&2; exit 2; }
dest="isaac/reports/sr5_benchmark/$(basename "$run")"
cd "$checkout"
mkdir -p "$dest"
for f in benchmark_summary.json git_revision.txt source.txt dls_unit_test.txt; do
    [[ ! -f "$run/$f" ]] || cp "$run/$f" "$dest/"
done
shopt -s nullglob
for d in "$run"/worlds_*; do
    [[ -d "$d" ]] || continue
    sub="$dest/$(basename "$d")"
    mkdir -p "$sub"
    for f in "$d"/summary.json "$d"/kinematics.json "$d"/contact_bindings.json "$d"/fixture_config.json "$d"/settling_*.json "$d"/repeat_*.json "$d"/error.log "$d"/live_control.json; do
        [[ ! -f "$f" ]] || cp "$f" "$sub/"
    done
done
for f in "$run"/worlds_*.log; do
    tail -n 2000 "$f" > "$dest/$(basename "$f")"
done
for f in "$run"/worlds_*_gpu.csv; do
    cp "$f" "$dest/"
done
printf '%s\n' "$dest"
