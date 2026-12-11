#!/usr/bin/env bash
# Export compact reports, not training depth archives or model weights.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="$checkout/unified_4090/gomp_campaign"
run="${1:-}"
if [[ -z "$run" ]]; then
    run="$(find "$root" -mindepth 1 -maxdepth 1 -type d -name 'run_*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
fi
[[ -n "$run" && -d "$run" ]] || { echo "No campaign run" >&2; exit 2; }
run="$(cd -- "$run" && pwd -P)"
[[ "$run" == "$root"/run_* && -f "$run/campaign_plan.json" ]] || exit 2
cd "$checkout"
dest="isaac/reports/gomp_campaign/$(basename "$run")"
mkdir -p "$dest"
shopt -s nullglob
for f in campaign_plan.json campaign_progress.json campaign_summary.json graspability_training.json; do
    [[ ! -f "$run/$f" ]] || cp "$run/$f" "$dest/"
done
for d in "$run"/run_*/dataset; do
    [[ -d "$d" ]] || continue
    sub="$dest/$(basename "$(dirname "$d")")"
    mkdir -p "$sub"
    python3 isaac/seed_pilot_audit.py "$d" > "$sub/seed_pilot_report.json.tmp" &&
        mv "$sub/seed_pilot_report.json.tmp" "$sub/seed_pilot_report.json" ||
        rm -f "$sub/seed_pilot_report.json.tmp"
    for f in collection_config.json summary.json fatal.json overnight_gate.json camera_gate.json startup.json live_progress.json inventory.json visual_integration_qualification.json; do
        [[ ! -f "$d/$f" ]] || cp "$d/$f" "$sub/"
    done
    [[ ! -f "$d/run.log" ]] || tail -n 600 "$d/run.log" > "$sub/run_tail.txt"
done
printf '%s\n' "$dest"
