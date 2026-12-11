#!/usr/bin/env bash
# Export lightweight visual-pilot evidence, including an interrupted run.
# Never copy RGB-D arrays, point clouds, model weights, or converted USDs.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
root="$checkout/unified_4090/seed_pilot"
run="${1:-}"
if [[ -z "$run" ]]; then
    run="$(find "$root" -mindepth 1 -maxdepth 1 -type d -name 'run_*' -printf '%T@ %p\n' | sort -nr | head -1 | cut -d' ' -f2-)"
fi
[[ -n "$run" && -d "$run" ]] || { echo 'No visual pilot run found' >&2; exit 2; }
run="$(cd -- "$run" && pwd -P)"
[[ "$run" == "$root"/run_* && -d "$run/dataset" ]] || { echo 'Invalid pilot run directory' >&2; exit 2; }
cd "$checkout"
dest="isaac/reports/seed_pilot/$(basename "$run")"
mkdir -p "$dest"
dataset="$run/dataset"
# Recompute metrics from atomic round commits, so results can be uploaded
# after Ctrl+C or a native crash even without the launcher's final report.
tmp="$(mktemp "$dest/.audit_XXXXXX")"
if python3 isaac/seed_pilot_audit.py "$dataset" > "$tmp"; then
    mv "$tmp" "$dest/seed_pilot_report.json"
else
    rm -f "$tmp"
    [[ ! -f "$run/seed_pilot_report.json" ]] || cp "$run/seed_pilot_report.json" "$dest/"
fi
shopt -s nullglob
for f in gpu_utilization.csv gpu_monitor_error.txt perf_events.jsonl overnight_gate.json summary.json collection_config.json fatal.json live_progress.json wrist_mount.json camera_gate.json native_contact_bindings.json support_gate.json world_mapping.json jacobian_check.json joint_ik_model_check.json visual_integration_qualification.json robot_dynamics_audit.json startup.json launch.json; do
    [[ ! -f "$dataset/$f" ]] || cp "$dataset/$f" "$dest/"
done
for f in run.log graspnet_daemon.log graspnet_preflight.log graspnet_install.log; do
    [[ ! -f "$dataset/$f" ]] || tail -n 1500 "$dataset/$f" > "$dest/${f%.log}.txt"
done
for f in "$dataset"/rounds/round_*.json; do
    mkdir -p "$dest/rounds"
    cp "$f" "$dest/rounds/"
done
for batch in "$dataset"/batches/r*; do
    [[ -d "$batch" ]] || continue
    sub="$dest/batches/$(basename "$batch")"
    mkdir -p "$sub"
    for f in "$batch"/sampling.json "$batch"/settling.json "$batch"/support_gate.json "$batch"/observation.json "$batch"/eligible_candidates.json "$batch"/graspnet_candidates.json "$batch"/states.json "$batch"/seed_placement.json "$batch"/random_pose_reset.json "$batch"/trial_*.json; do
        [[ ! -f "$f" ]] || cp "$f" "$sub/"
    done
done
printf '%s\n' "$dest"
