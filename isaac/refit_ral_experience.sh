#!/usr/bin/env bash
# Consolidate previous verified endpoint evidence. No simulator or GPU training.
set -euo pipefail
checkout="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
platform="${SRNEW_ROOT:-$(dirname -- "$checkout")}"
campaign="$(realpath "${1:?Pass source campaign directory}")"
run="$(realpath "${2:?Pass completed visual PPO run directory}")"
[[ "$campaign" == "$checkout"/unified_4090/gomp_campaign/run_* && -f "$campaign/campaign_plan.json" ]] || { echo "Invalid source campaign" >&2; exit 2; }
[[ "$run" == "$checkout"/unified_4090/visual_ppo/run_* && -f "$run/training_progress.json" ]] || { echo "Invalid PPO run" >&2; exit 2; }
unset PYTHONPATH LD_LIBRARY_PATH LD_PRELOAD
source "$platform/scripts/common.sh"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$checkout/isaac:${PYTHONPATH:-}"
out="$run/experience_refit"
mkdir -p "$out"
"$PYTHON" "$checkout/isaac/ral_audit_scaled_ppo.py" "$run" --output "$out/scaled_ppo_audit.json"
"$PYTHON" "$checkout/isaac/ral_graspability_train.py" "$campaign" \
    --ppo-run "$run" --output-dir "$out" --epochs 40 --device cpu --exploratory
dest="$checkout/isaac/reports/live_visual_ppo/$(basename "$run")/experience_refit"
mkdir -p "$dest"
cp "$out/scaled_ppo_audit.json" "$out/graspability_training.json" "$dest/"
echo "REFIT_REPORT: $dest"
echo "Checkpoint remains local in $out (not automatically qualified for PPO reward)"
