#!/usr/bin/env bash
# Compact report only: preserve raw RGB-D and videos in the original run.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="$checkout/unified_4090/recovery_probe"
run="${1:-}"
if [[ -z "$run" ]]; then run="$(find "$root" -mindepth 1 -maxdepth 1 -type d -name 'run_*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)";fi
[[ -n "$run" && -d "$run" ]] || exit 2
run="$(cd -- "$run" && pwd -P)"
[[ "$run" == "$root"/run_* ]] || exit 2
cd "$checkout"
dest="isaac/reports/recovery_probe/$(basename "$run")"
mkdir -p "$dest"
shopt -s nullglob
for f in "$run"/probe_config.json "$run"/probe_progress.json "$run"/dataset/fatal.json "$run"/dataset/summary.json "$run"/dataset/live_progress.json "$run"/dataset/collection_config.json "$run"/dataset/world_mapping.json; do
    [[ ! -f "$f" ]] || cp "$f" "$dest/"
done
for d in "$run"/dataset/paired_probes/round_*; do
    sub="$dest/$(basename "$d")";mkdir -p "$sub"
    [[ ! -f "$d/pair_ledger.json" ]] || cp "$d/pair_ledger.json" "$sub/"
    [[ ! -f "$d/calibration_ledger.json" ]] || cp "$d/calibration_ledger.json" "$sub/"
    for branch in "$d"/direct_* "$d"/intervention_* "$d"/idle_* "$d"/fixed_* "$d"/vision_*;do
        b="$sub/$(basename "$branch")";mkdir -p "$b"
        for f in "$branch"/states.json "$branch"/settling.json "$branch"/eligible_candidates.json "$branch"/support_gate.json;do [[ ! -f "$f" ]] || cp "$f" "$b/";done
    done
done
[[ ! -f "$run/dataset/run.log" ]] || tail -n 1800 "$run/dataset/run.log" > "$dest/run_tail.txt"
# The evidence JSON includes exact start/end physical reports. Videos
# themselves remain on localhost; do not push them with the report.
for f in "$checkout"/unified_4090/recovery_gallery/case_*/evidence.json;do
    if grep -Fq "$(basename "$run"):" "$f";then
        b="$dest/video_evidence/$(basename "$(dirname "$f")")";mkdir -p "$b"
        cp "$f" "$b/"
        for p in "$(dirname "$f")"/initial_physical_report.json "$(dirname "$f")"/final_physical_report.json;do
            [[ ! -f "$p" ]] || cp "$p" "$b/"
        done
    fi
done
printf '%s\n' "$dest"
