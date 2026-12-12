#!/usr/bin/env bash
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="$checkout/unified_4090/visual_ppo"
run="${1:-}"
if [[ -z "$run" ]]; then run="$(find "$root" -mindepth 1 -maxdepth 1 -type d -name 'run_*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)";fi
[[ -n "$run" && -d "$run" ]] || exit 2
run="$(cd -- "$run" && pwd -P)"
[[ "$run" == "$root"/run_* ]] || exit 2
cd "$checkout"
dest="isaac/reports/live_visual_ppo/$(basename "$run")"
mkdir -p "$dest"
shopt -s nullglob
for f in "$run"/training_progress.json "$run"/ppo_config.json "$run"/renderer_qualification.json "$run"/ppo_error.json "$run"/start_*.json; do [[ ! -f "$f" ]] || cp "$f" "$dest/";done
for f in "$run"/updates/update_*.json; do mkdir -p "$dest/updates";cp "$f" "$dest/updates/";done
for f in "$run"/dataset/fatal.json "$run"/dataset/summary.json "$run"/dataset/live_progress.json "$run"/dataset/collection_config.json "$run"/dataset/joint_ik_model_check.json; do [[ ! -f "$f" ]] || cp "$f" "$dest/";done
for d in "$run"/dataset/ppo_episodes/update_*; do
    sub="$dest/episodes/$(basename "$d")";mkdir -p "$sub"
    for f in "$d"/ppo_outcome.json "$d"/optimizer_evidence.json "$d"/states.json "$d"/settling.json "$d"/eligible_candidates.json "$d"/support_gate.json;do [[ ! -f "$f" ]] || cp "$f" "$sub/";done
done
[[ ! -f "$run/dataset/run.log" ]] || tail -n 1800 "$run/dataset/run.log" > "$dest/run_tail.txt"
printf '%s\n' "$dest"
